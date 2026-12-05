"""Deterministic overlap-purged temporal planning; no model fitting or scoring."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.cicids2017 import ATTACK_CLASSES, CICProtocol


PARTITIONS = ("fit", "validation", "test")


def related_flow_groups(metadata: pd.DataFrame, protocol: CICProtocol) -> pd.Series:
    """Group global bidirectional interval episodes, not proven packet-level TCP sessions."""
    required = {"src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp_utc", "flow_end_utc"}
    if metadata.empty or not metadata.index.is_unique or not required <= set(metadata.columns):
        raise ValueError("Related-flow grouping requires nonempty uniquely indexed metadata.")
    for name in ("timestamp_utc", "flow_end_utc"):
        if not isinstance(metadata[name].dtype, pd.DatetimeTZDtype) or str(metadata[name].dt.tz) != "UTC":
            raise ValueError("Related-flow intervals must use timezone-aware UTC timestamps.")
    if metadata[list(required)].isna().any().any() or (metadata.flow_end_utc < metadata.timestamp_utc).any():
        raise ValueError("Invalid related-flow metadata or intervals.")
    keys = []
    for row in metadata.itertuples():
        first, second = sorted(((row.src_ip, int(row.src_port)), (row.dst_ip, int(row.dst_port))))
        keys.append(json.dumps([first, second, int(row.protocol)], separators=(",", ":")))
    ordered = pd.DataFrame({"key": keys, "start": metadata.timestamp_utc, "end": metadata.flow_end_utc,
                            "row_id": metadata.index.astype(str)}, index=metadata.index)
    ordered = ordered.rename_axis(None)
    ordered = ordered.sort_values(["key", "start", "end", "row_id"], kind="mergesort")
    previous_end = ordered.groupby("key", sort=False).end.cummax().groupby(ordered.key, sort=False).shift()
    new_episode = previous_end.isna() | ordered.start.gt(previous_end + pd.Timedelta(seconds=protocol.episode_gap_seconds))
    ordered["episode"] = new_episode.groupby(ordered.key, sort=False).cumsum()
    starts = ordered.groupby(["key", "episode"], sort=False).start.transform("min")
    groups = pd.Series([hashlib.sha256(json.dumps([key, start.isoformat()]).encode()).hexdigest()
                        for key, start in zip(ordered.key, starts)], index=ordered.index, name="related_flow_group")
    return groups.reindex(metadata.index)


def temporal_membership(metadata: pd.DataFrame, feature_groups: pd.Series, protocol: CICProtocol) -> pd.DataFrame:
    """Preserve later holdouts; purge earlier rows connected by features or related-flow episodes."""
    if not metadata.index.equals(feature_groups.index) or feature_groups.isna().any():
        raise ValueError("Feature groups must be complete and exactly aligned with metadata.")
    episodes = related_flow_groups(metadata, protocol)
    dates = metadata.timestamp_utc.dt.strftime("%Y-%m-%d")
    role_map = {"2017-07-03": 0, "2017-07-04": 0, "2017-07-05": 0, "2017-07-06": 1, "2017-07-07": 2}
    if not dates.isin(role_map).all() or metadata.flow_end_utc.ge(pd.Timestamp("2017-07-08", tz="UTC")).any():
        raise ValueError("Temporal protocol requires the audited July 3-7 capture window.")
    positions = np.arange(len(metadata))
    edge_rows, edge_columns = [], []
    for groups in (feature_groups, episodes):
        codes, unique = pd.factorize(groups, sort=False)
        first = np.full(len(unique), len(metadata), dtype=np.int64)
        np.minimum.at(first, codes, positions)
        representative = first[codes]
        repeated = positions != representative
        edge_rows.append(positions[repeated])
        edge_columns.append(representative[repeated])
    rows, columns = np.concatenate(edge_rows), np.concatenate(edge_columns)
    graph = coo_matrix((np.ones(len(rows), dtype=bool), (rows, columns)), shape=(len(metadata), len(metadata))).tocsr()
    count, components = connected_components(graph, directed=False)
    nominal = dates.map(role_map).to_numpy(dtype=np.int8)
    effective = nominal.copy()
    for cutoff, role in (("2017-07-06", 1), ("2017-07-07", 2)):
        effective[metadata.flow_end_utc.ge(pd.Timestamp(cutoff, tz="UTC")).to_numpy()] = role
    latest = np.zeros(count, dtype=np.int8)
    np.maximum.at(latest, components, effective)
    retained = nominal == latest[components]
    result = pd.DataFrame({"nominal_partition": np.asarray(PARTITIONS)[nominal],
                           "partition": np.where(retained, np.asarray(PARTITIONS)[nominal], "purged"),
                           "dependency_group": components,
                           "feature_group": feature_groups.to_numpy(),
                           "related_flow_group": episodes.to_numpy(),
                           "reason": np.where(retained, "retained", np.where(effective > nominal,
                               "crosses_time_boundary", "connected_to_later_partition"))}, index=metadata.index)
    for name in ("dependency_group", "feature_group", "related_flow_group"):
        if result.loc[retained].groupby(name).partition.nunique().gt(1).any():
            raise AssertionError("Retained partitions overlap.")
    return result


def partition_support(membership: pd.DataFrame, binary: pd.Series, categories: pd.Series) -> dict:
    """Expose sparse/unseen classes and unusable binary partitions without rerolling a split."""
    if (membership.empty or "partition" not in membership or not membership.index.is_unique
            or not membership.index.equals(binary.index) or not binary.index.equals(categories.index)):
        raise ValueError("Support inputs must be uniquely indexed and exactly aligned.")
    if not binary.isin([0, 1]).all() or not categories.isin(ATTACK_CLASSES).all():
        raise ValueError("Support inputs contain unknown targets.")
    if binary.ne(categories.ne("BENIGN").astype(int)).any():
        raise ValueError("Binary targets disagree with attack categories.")
    if not membership.partition.isin([*PARTITIONS, "purged"]).all():
        raise ValueError("Unknown partition name.")
    support = {}
    fitted_classes = set(categories.loc[membership.partition.eq("fit")])
    for name in PARTITIONS:
        keep = membership.partition.eq(name)
        support[name] = {"rows": int(keep.sum()), "binary": {int(k): int(v) for k, v in binary.loc[keep].value_counts().items()},
                         "classes": {category: int(categories.loc[keep].eq(category).sum()) for category in ATTACK_CLASSES},
                         "unseen_in_fit": sorted(set(categories.loc[keep]) - fitted_classes)}
    return {"partitions": support, "purged_rows": int(membership.partition.eq("purged").sum()),
            "binary_ready": all(set(item["binary"]) == {0, 1} for item in support.values()),
            "closed_set_multiclass": not any(item["unseen_in_fit"] for item in support.values())}
