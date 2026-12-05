from dataclasses import replace
import hashlib

import numpy as np
import pandas as pd
import pytest

from src import cicids2017 as cic
from src import cicids2017_protocol as planning


@pytest.fixture
def policy():
    return cic.CICProtocol(attempted_policy="observed-behaviour")


def source_frame(changes=None, source="monday.csv"):
    result = []
    for index, changes in enumerate(changes or [{}]):
        row = dict.fromkeys(cic.SOURCE_COLUMNS, "0")
        row.update({"id": str(index), "Flow ID": f"fixture-{index}", "Src IP": "192.0.2.1",
                    "Dst IP": "198.51.100.2", "Src Port": "12000", "Dst Port": "443", "Protocol": "6",
                    "Timestamp": cic.SOURCE_DATES[source] + " 12:00:00.000000", "Flow Duration": "1000000",
                    "Label": "BENIGN", "Attempted Category": "-1", "ICMP Code": "-1", "ICMP Type": "-1"})
        row.update(changes)
        result.append(row)
    return pd.DataFrame(result, columns=cic.SOURCE_COLUMNS)


def prepare(frame, policy, source="monday.csv", offset=0):
    return cic.prepare_chunk(frame, source_file=source, row_offset=offset, protocol=policy)


def metadata(times, durations=None):
    times = pd.to_datetime(times, utc=True)
    result = pd.DataFrame({"timestamp_utc": times,
        "flow_end_utc": times + pd.to_timedelta(durations or [0] * len(times), unit="s"),
        "src_ip": "192.0.2.1", "dst_ip": "198.51.100.2", "src_port": 12000, "dst_port": 443,
        "protocol": 6}, index=[f"row-{index}" for index in range(len(times))])
    return result


def test_primary_and_port_sensitivity_schemas_are_separate_from_nsl_kdd(policy):
    assert len(cic.SOURCE_COLUMNS) == 91 and len(cic.SOURCE_LABELS) == 27
    assert len(policy.feature_columns) == 80
    assert len(replace(policy, include_ports=True).feature_columns) == 82
    assert not set(policy.feature_columns) & (cic.METADATA_COLUMNS | set(cic.SUSPECT_COLUMNS) | {"Src Port", "Dst Port"})
    assert "Protocol" in policy.feature_columns


@pytest.mark.parametrize("changes", [{"attempted_policy": "guess"}, {"include_ports": 1},
    {"episode_gap_seconds": True}, {"episode_gap_seconds": -1}, {"episode_gap_seconds": 3601}])
def test_policy_rejects_implicit_or_invalid_decisions(policy, changes):
    with pytest.raises(ValueError):
        replace(policy, **changes)


def test_attempted_policy_is_required():
    with pytest.raises(TypeError):
        cic.CICProtocol()


@pytest.mark.parametrize("name,expected", [("observed-behaviour", "BENIGN"), ("attack-intent", "Botnet")])
def test_attempted_targets_are_explicit_and_source_is_unchanged(name, expected):
    raw = source_frame([{"Label": "Botnet - Attempted", "Attempted Category": "0"}])
    before = raw.copy(deep=True)
    result = prepare(raw, cic.CICProtocol(attempted_policy=name))
    assert result.attack_categories.item() == expected
    assert result.binary_labels.item() == int(expected != "BENIGN")
    assert result.metadata.raw_label.item() == "Botnet - Attempted"
    assert "Attempted Category" not in result.features
    pd.testing.assert_frame_equal(raw, before)


def test_all_audited_labels_are_recognized_without_nsl_taxonomy(policy):
    raw = source_frame([{"Label": label, "Attempted Category": "0" if label.endswith(" - Attempted") else "-1"}
                        for label in sorted(cic.SOURCE_LABELS)])
    result = prepare(raw, policy)
    assert len(result.features) == 27 and set(result.attack_categories) == set(cic.ATTACK_CLASSES)


@pytest.mark.parametrize("value", ["inf", "-inf", "NaN", "not-a-number", "-1", True])
def test_invalid_selected_predictors_are_quarantined_not_imputed(policy, value):
    raw = source_frame([{"Flow Bytes/s": value}, {}])
    before = raw.copy(deep=True)
    result = prepare(raw, policy, offset=100)
    assert list(result.features.index) == ["monday.csv:102"]
    assert list(result.quarantine.index) == ["monday.csv:101"]
    assert "Flow Bytes/s" in result.quarantine.reason.item()
    assert result.quarantine.source_row.item() == 101
    pd.testing.assert_frame_equal(raw, before)


def test_suspect_headers_do_not_discard_rare_attack_rows(policy):
    result = prepare(source_frame([{"Label": "Heartbleed", "Fwd Header Length": "-32708"}]), policy)
    assert len(result.features) == 1 and result.quarantine.empty
    assert result.metadata.suspect_header_measurement.item()
    assert result.attack_categories.item() == "Heartbleed"


@pytest.mark.parametrize("protocol,code,kind,valid", [("0", "-1", "-1", True), ("6", "-1", "-1", True),
    ("17", "-1", "-1", True), ("1", "0", "8", True), ("1", "-1", "8", False),
    ("6", "0", "0", False), ("1", "0.5", "8", False)])
def test_icmp_sentinels_are_not_blanket_negative_rejections(policy, protocol, code, kind, valid):
    result = prepare(source_frame([{"Protocol": protocol, "ICMP Code": code, "ICMP Type": kind}]), policy)
    assert len(result.features) == int(valid)
    assert len(result.quarantine) == int(not valid)


@pytest.mark.parametrize("changes", [{"Label": "unknown"}, {"Label": "BENIGN "}, {"Attempted Category": "0"},
    {"Attempted Category": "-2"}, {"Attempted Category": "0.5"}, {"Src IP": "invalid"}, {"Dst Port": "65536"},
    {"Src Port": "1.5"}, {"Protocol": "256"}, {"id": True}, {"Flow ID": " "},
    {"Timestamp": "2017-07-04 12:00:00.000000"}, {"Flow Bytes/s": ""}])
def test_invalid_source_or_metadata_fails_explicitly(policy, changes):
    with pytest.raises(ValueError):
        prepare(source_frame([changes]), policy)


def test_schema_rejects_extra_missing_and_duplicate_columns(policy):
    frame = source_frame()
    for invalid in (frame.drop(columns="Label"), frame.assign(extra="0"), pd.concat([frame, frame[["Label"]]], axis=1)):
        with pytest.raises(ValueError):
            prepare(invalid, policy)


@pytest.mark.parametrize("timestamp", ["2017-07-03 12:00:00", "2017-07-03 12:00:00.123456"])
def test_timestamp_formats_are_explicit_and_utc(policy, timestamp):
    result = prepare(source_frame([{"Timestamp": timestamp}]), policy)
    assert result.metadata.timestamp_utc.item() == pd.Timestamp(timestamp, tz="UTC")


def test_ambiguous_timestamp_is_not_guessed(policy):
    with pytest.raises(ValueError, match="Timestamp"):
        prepare(source_frame([{"Timestamp": "03/07/2017 12:00:00"}]), policy)


def test_source_chunk_loader_checks_identity_header_counts_and_offsets(tmp_path):
    path = tmp_path / "monday.csv"
    source_frame([{}, {}, {}, {}, {}]).to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    chunks = list(cic.iter_source_chunks(path, expected_sha256=digest, expected_rows=5, chunk_size=2))
    assert [(offset, len(frame)) for offset, frame in chunks] == [(0, 2), (2, 2), (4, 1)]
    with pytest.raises(ValueError, match="checksum"):
        list(cic.iter_source_chunks(path, expected_sha256="0" * 64, expected_rows=5))
    with pytest.raises(ValueError, match="row count"):
        list(cic.iter_source_chunks(path, expected_sha256=digest, expected_rows=4))
    source_frame().assign(extra="0").to_csv(path, index=False)
    with pytest.raises(ValueError, match="header"):
        list(cic.iter_source_chunks(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), expected_rows=1))


def test_source_changed_during_iteration_is_detected(tmp_path):
    path = tmp_path / "monday.csv"
    source_frame([{}, {}]).to_csv(path, index=False)
    reader = cic.iter_source_chunks(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), expected_rows=2, chunk_size=1)
    next(reader)
    with path.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="changed"):
        list(reader)


@pytest.mark.parametrize("changes", [{"chunk_size": True}, {"chunk_size": 0}, {"expected_rows": 0}, {"expected_sha256": "bad"}])
def test_source_loader_rejects_invalid_parameters(tmp_path, changes):
    with pytest.raises(ValueError):
        list(cic.iter_source_chunks(tmp_path / "monday.csv", **{"expected_rows": 1, "expected_sha256": "0" * 64, **changes}))


def test_fingerprints_ignore_labels_identifiers_and_excluded_ports(policy):
    first = prepare(source_frame(), policy)
    second = prepare(source_frame([{"Label": "DoS Hulk", "id": "99", "Src IP": "203.0.113.1", "Src Port": "22"}]), policy)
    assert cic.feature_fingerprints(first.features, policy).item() == cic.feature_fingerprints(second.features, policy).item()
    port_policy = replace(policy, include_ports=True)
    assert cic.feature_fingerprints(prepare(source_frame(), port_policy).features, port_policy).item() != cic.feature_fingerprints(
        prepare(source_frame([{"Src Port": "22"}]), port_policy).features, port_policy).item()


def test_fingerprints_canonicalize_signed_zero_and_require_schema_and_finite_values(policy):
    first = prepare(source_frame(), policy).features
    changed = first.copy()
    changed["Flow Bytes/s"] = -0.0
    assert cic.feature_fingerprints(first, policy).item() == cic.feature_fingerprints(changed, policy).item()
    with pytest.raises(ValueError, match="schema"):
        cic.feature_fingerprints(first[first.columns[::-1]], policy)
    with pytest.raises(ValueError, match="Non-finite"):
        cic.feature_fingerprints(first.assign(**{"Flow Bytes/s": np.inf}), policy)


def test_transformer_is_unfitted_and_holdout_does_not_change_training_statistics(policy):
    fitting = prepare(source_frame([{"Flow Bytes/s": "100"}, {"Flow Bytes/s": "300"}]), policy).features
    holdout = prepare(source_frame([{"Flow Bytes/s": "1000000000", "Protocol": "99"}]), policy).features
    transformer = cic.make_preprocessor(policy)
    assert not hasattr(transformer, "transformers_")
    transformer.fit(fitting)
    scaler = transformer.named_transformers_["numeric"]
    means = scaler.mean_.copy()
    assert means[list(name for name in policy.feature_columns if name != "Protocol").index("Flow Bytes/s")] == 200
    result = transformer.transform(holdout)
    np.testing.assert_array_equal(scaler.mean_, means)
    assert np.isfinite(result).all()
    assert transformer.named_transformers_["protocol"].categories_[0].tolist() == ["6"]


def test_related_episodes_use_running_interval_end_and_reverse_direction(policy):
    frame = metadata(["2017-07-03T12:00:00Z", "2017-07-03T12:00:10Z", "2017-07-03T12:04:10Z"], [300, 1, 1])
    frame.loc["row-1", ["src_ip", "dst_ip", "src_port", "dst_port"]] = ["198.51.100.2", "192.0.2.1", 443, 12000]
    groups = planning.related_flow_groups(frame, replace(policy, episode_gap_seconds=0))
    assert groups.nunique() == 1
    pd.testing.assert_series_equal(planning.related_flow_groups(frame.iloc[::-1], replace(policy, episode_gap_seconds=0)).sort_index(), groups.sort_index())


def test_temporal_planning_accepts_the_named_index_from_preparation(policy):
    batch = prepare(source_frame([{}, {}]), policy)
    assert batch.metadata.index.name == "row_id"
    groups = cic.feature_fingerprints(batch.features, policy)
    result = planning.temporal_membership(batch.metadata, groups, policy)
    pd.testing.assert_index_equal(result.index, batch.metadata.index)
    assert result.partition.tolist() == ["fit", "fit"]
    reversed_result = planning.temporal_membership(batch.metadata.iloc[::-1], groups.iloc[::-1], policy)
    pd.testing.assert_series_equal(reversed_result.partition.sort_index(), result.partition.sort_index())


@pytest.mark.parametrize("kind", ["naive", "non-utc", "string"])
def test_related_intervals_require_validated_utc_metadata(policy, kind):
    frame = metadata(["2017-07-03T12:00:00Z"])
    if kind == "naive":
        frame["timestamp_utc"] = frame.timestamp_utc.dt.tz_localize(None)
    elif kind == "non-utc":
        frame["timestamp_utc"] = frame.timestamp_utc.dt.tz_convert("Europe/Brussels")
    else:
        frame["timestamp_utc"] = frame.timestamp_utc.astype(str)
    with pytest.raises(ValueError, match="UTC"):
        planning.related_flow_groups(frame, policy)


@pytest.mark.parametrize("seconds,expected", [(120, 1), (120.000001, 2)])
def test_related_episode_gap_boundary_is_explicit(policy, seconds, expected):
    frame = metadata(["2017-07-03T12:00:00Z", "2017-07-03T12:00:00Z"])
    frame.loc["row-1", ["timestamp_utc", "flow_end_utc"]] += pd.Timedelta(seconds=seconds)
    assert planning.related_flow_groups(frame, policy).nunique() == expected


def test_temporal_purge_handles_transitive_feature_and_episode_links(policy):
    frame = metadata(["2017-07-05T12:00:00Z", "2017-07-06T12:00:00Z", "2017-07-06T12:01:00Z",
                      "2017-07-07T12:00:00Z", "2017-07-05T12:00:00Z", "2017-07-06T12:00:00Z"])
    frame["src_port"] = [1, 2, 2, 3, 4, 5]
    groups = pd.Series(["a", "a", "b", "b", "c", "d"], index=frame.index)
    result = planning.temporal_membership(frame, groups, policy)
    assert result.partition.tolist() == ["purged", "purged", "purged", "test", "fit", "validation"]
    retained = result.loc[result.partition.ne("purged")]
    assert retained.groupby("dependency_group").partition.nunique().max() == 1
    shuffled = planning.temporal_membership(frame.iloc[::-1], groups.iloc[::-1], policy)
    pd.testing.assert_series_equal(shuffled.partition.sort_index(), result.partition.sort_index())


def test_flow_crossing_midnight_is_purged_without_a_matching_future_row(policy):
    frame = metadata(["2017-07-05T23:59:59Z", "2017-07-06T12:00:00Z", "2017-07-07T12:00:00Z"], [1, 0, 0])
    result = planning.temporal_membership(frame, pd.Series(["a", "b", "c"], index=frame.index), policy)
    assert result.loc["row-0", "partition"] == "purged"
    assert result.loc["row-0", "reason"] == "crosses_time_boundary"


def test_partition_alignment_and_capture_window_are_checked(policy):
    frame = metadata(["2017-07-03T12:00:00Z", "2017-07-07T12:00:00Z"])
    groups = pd.Series(["a", "b"], index=frame.index)
    with pytest.raises(ValueError, match="aligned"):
        planning.temporal_membership(frame, groups.iloc[::-1], policy)
    frame.loc["row-1", "flow_end_utc"] = pd.Timestamp("2017-07-08", tz="UTC")
    with pytest.raises(ValueError, match="capture window"):
        planning.temporal_membership(frame, groups, policy)


def test_support_discloses_unseen_classes_and_single_class_partitions():
    membership = pd.DataFrame({"partition": ["fit", "fit", "validation", "test", "purged"]})
    classes = pd.Series(["BENIGN", "FTP-Patator", "DoS Hulk", "Botnet", "BENIGN"])
    result = planning.partition_support(membership, classes.ne("BENIGN").astype(int), classes)
    assert not result["closed_set_multiclass"] and not result["binary_ready"]
    assert result["partitions"]["test"]["unseen_in_fit"] == ["Botnet"]
    assert result["purged_rows"] == 1


def test_support_rejects_empty_and_inconsistent_targets():
    membership = pd.DataFrame({"partition": ["fit"]})
    classes = pd.Series(["BENIGN"])
    with pytest.raises(ValueError, match="disagree"):
        planning.partition_support(membership, pd.Series([1]), classes)
    with pytest.raises(ValueError, match="aligned"):
        planning.partition_support(membership.iloc[:0], pd.Series(dtype=int), pd.Series(dtype=str))
