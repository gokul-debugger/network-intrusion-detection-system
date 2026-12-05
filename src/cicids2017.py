"""Isolated, non-training preparation for the audited CNS2022 CIC-IDS2017 release."""

import csv
from dataclasses import dataclass
import hashlib
import ipaddress
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROTOCOL_VERSION = "cicids2017-cns2022-preparation-v1-draft"
SOURCE_DATES = dict(zip(
    ("monday.csv", "tuesday.csv", "wednesday.csv", "thursday.csv", "friday.csv"),
    ("2017-07-03", "2017-07-04", "2017-07-05", "2017-07-06", "2017-07-07"),
))
SOURCE_COLUMNS = (
    "id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp",
    "Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet",
    "Total Length of Bwd Packet", "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max",
    "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "Fwd RST Flags",
    "Bwd RST Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
    "PSH Flag Count", "ACK Flag Count", "URG Flag Count", "CWR Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Fwd Segment Size Avg", "Bwd Segment Size Avg",
    "Fwd Bytes/Bulk Avg", "Fwd Packet/Bulk Avg", "Fwd Bulk Rate Avg", "Bwd Bytes/Bulk Avg",
    "Bwd Packet/Bulk Avg", "Bwd Bulk Rate Avg", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes", "FWD Init Win Bytes", "Bwd Init Win Bytes",
    "Fwd Act Data Pkts", "Fwd Seg Size Min", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min", "ICMP Code", "ICMP Type",
    "Total TCP Flow Time", "Label", "Attempted Category",
)
METADATA_COLUMNS = frozenset(("id", "Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "Attempted Category"))
SUSPECT_COLUMNS = ("Fwd Header Length", "Bwd Header Length")
ATTACK_CLASSES = (
    "BENIGN", "Botnet", "DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS Slowloris",
    "FTP-Patator", "Heartbleed", "Infiltration", "Infiltration - Portscan", "Portscan",
    "SSH-Patator", "Web Attack - Brute Force", "Web Attack - SQL Injection", "Web Attack - XSS",
)
ATTEMPTED_BASES = frozenset((
    "Botnet", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS Slowloris", "FTP-Patator",
    "Infiltration", "SSH-Patator", "Web Attack - Brute Force", "Web Attack - SQL Injection", "Web Attack - XSS",
))
SOURCE_LABELS = frozenset(ATTACK_CLASSES) | {name + " - Attempted" for name in ATTEMPTED_BASES}


@dataclass(frozen=True, kw_only=True)
class CICProtocol:
    attempted_policy: str
    include_ports: bool = False
    episode_gap_seconds: int = 120

    def __post_init__(self):
        if self.attempted_policy not in ("observed-behaviour", "attack-intent"):
            raise ValueError("Choose an explicit attempted policy: observed-behaviour or attack-intent.")
        if not isinstance(self.include_ports, bool):
            raise ValueError("include_ports must be a boolean.")
        if (isinstance(self.episode_gap_seconds, bool) or not isinstance(self.episode_gap_seconds, int)
                or not 0 <= self.episode_gap_seconds <= 3600):
            raise ValueError("Episode gap must be an integer between zero and 3600 seconds.")

    @property
    def feature_columns(self) -> tuple[str, ...]:
        excluded = METADATA_COLUMNS | set(SUSPECT_COLUMNS)
        if not self.include_ports:
            excluded |= {"Src Port", "Dst Port"}
        return tuple(name for name in SOURCE_COLUMNS if name not in excluded)


@dataclass(frozen=True)
class PreparedBatch:
    features: pd.DataFrame
    binary_labels: pd.Series
    attack_categories: pd.Series
    metadata: pd.DataFrame
    quarantine: pd.DataFrame


def _integer_metadata(values: pd.Series, name: str, minimum: int, maximum: int) -> pd.Series:
    numeric = pd.to_numeric(values.astype("string"), errors="coerce").astype(float)
    if (not np.isfinite(numeric).all() or not numeric.between(minimum, maximum).all()
            or numeric.mod(1).ne(0).any()):
        raise ValueError(f"Invalid integer metadata: {name}.")
    return numeric.astype("int64")


def iter_source_chunks(path: Path, *, expected_sha256: str, expected_rows: int, chunk_size: int = 50_000):
    """Yield (data-row offset, unchanged string frame); exhaust to verify count and final hash."""
    path = Path(path)
    if path.name not in SOURCE_DATES or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Supply a known daily filename and its recorded SHA-256.")
    for name, value, maximum in (("expected_rows", expected_rows, 10_000_000), ("chunk_size", chunk_size, 100_000)):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"Invalid {name}.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("CIC source checksum does not match the recorded input.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if tuple(next(csv.reader(stream, strict=True), ())) != SOURCE_COLUMNS:
            raise ValueError("CIC source header must exactly match the audited 91-column schema.")
    count = 0
    with pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False,
                     chunksize=chunk_size, on_bad_lines="error", encoding="utf-8-sig") as reader:
        for frame in reader:
            if (tuple(frame.columns) != SOURCE_COLUMNS or not isinstance(frame.index, pd.RangeIndex)
                    or frame.isna().any().any() or frame.eq("").any().any()):
                raise ValueError("Malformed or empty CIC source fields; rows are not silently skipped.")
            yield count, frame
            count += len(frame)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("CIC source changed while being read.")
    if count != expected_rows:
        raise ValueError("CIC source row count does not match the recorded release.")


def prepare_chunk(frame: pd.DataFrame, *, source_file: str, row_offset: int, protocol: CICProtocol) -> PreparedBatch:
    """Derive separate features/targets; quarantine bad predictors without mutating source rows."""
    if frame.empty or frame.columns.duplicated().any() or set(frame.columns) != set(SOURCE_COLUMNS):
        raise ValueError("Preparation requires a nonempty audited 91-column CIC source frame.")
    if source_file not in SOURCE_DATES or isinstance(row_offset, bool) or not isinstance(row_offset, int) or row_offset < 0:
        raise ValueError("Supply the source filename and a non-negative data-row offset.")
    raw = frame.loc[:, list(SOURCE_COLUMNS)].copy().reset_index(drop=True)
    if raw.isna().any().any() or raw.astype("string").eq("").any().any():
        raise ValueError("Empty source fields must be investigated, not silently imputed.")
    raw.index = pd.Index([f"{source_file}:{row_offset + index + 1}" for index in range(len(raw))], name="row_id")
    labels = raw["Label"]
    if not labels.isin(SOURCE_LABELS).all():
        raise ValueError("Unknown or padded CIC source label.")
    attempted = labels.str.endswith(" - Attempted")
    category = _integer_metadata(raw["Attempted Category"], "Attempted Category", -1, 6)
    if not np.array_equal(category.ne(-1).to_numpy(), attempted.to_numpy()):
        raise ValueError("Attempted annotation disagrees with the source label.")
    timestamp = pd.to_datetime(raw["Timestamp"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce", utc=True)
    whole_seconds = pd.to_datetime(raw.loc[timestamp.isna(), "Timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce", utc=True)
    timestamp = timestamp.fillna(whole_seconds)
    if timestamp.isna().any() or timestamp.dt.strftime("%Y-%m-%d").ne(SOURCE_DATES[source_file]).any():
        raise ValueError("Timestamp must be valid UTC data from the declared capture day.")
    metadata = pd.DataFrame({"source_file": source_file, "source_row": np.arange(row_offset + 1, row_offset + len(raw) + 1),
                             "timestamp_utc": timestamp, "raw_label": labels, "attempted_category": category,
                             "is_attempted": attempted, "original_id": raw["id"], "original_flow_id": raw["Flow ID"]}, index=raw.index)
    for name, output in (("Src IP", "src_ip"), ("Dst IP", "dst_ip")):
        try:
            mapping = {value: ipaddress.ip_address(value).compressed for value in raw[name].unique()}
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid address metadata in {name}.") from error
        metadata[output] = raw[name].map(mapping)
    for name, output in (("Src Port", "src_port"), ("Dst Port", "dst_port")):
        metadata[output] = _integer_metadata(raw[name], name, 0, 65535)
    metadata["protocol"] = _integer_metadata(raw["Protocol"], "Protocol", 0, 255)
    _integer_metadata(raw["id"], "id", 0, 2**53 - 1)
    if raw["Flow ID"].astype("string").str.strip().eq("").any():
        raise ValueError("Empty flow identifier metadata.")
    numeric = raw.loc[:, list(protocol.feature_columns)].apply(lambda column: pd.to_numeric(column.astype("string"), errors="coerce")).astype(float)
    invalid = ~np.isfinite(numeric)
    for name in protocol.feature_columns:
        if name in ("ICMP Code", "ICMP Type"):
            invalid[name] |= ((metadata.protocol.eq(1) & (~numeric[name].between(0, 255) | numeric[name].mod(1).ne(0)))
                              | (metadata.protocol.ne(1) & numeric[name].ne(-1)))
        else:
            invalid[name] |= numeric[name].lt(0)
    bad = invalid.any(axis=1)
    quarantine = raw.loc[bad].copy()
    quarantine["source_file"] = source_file
    quarantine["source_row"] = metadata.loc[bad, "source_row"]
    quarantine["reason"] = ["invalid_predictor:" + ",".join(invalid.columns[values]) for values in invalid.loc[bad].to_numpy()]
    suspect = raw.loc[:, list(SUSPECT_COLUMNS)].apply(lambda column: pd.to_numeric(column.astype("string"), errors="coerce")).astype(float)
    metadata["suspect_header_measurement"] = (~np.isfinite(suspect) | suspect.lt(0)).any(axis=1)
    metadata = metadata.loc[~bad].copy()
    features = numeric.loc[~bad].copy()
    try:
        metadata["flow_end_utc"] = metadata.timestamp_utc + pd.to_timedelta(features["Flow Duration"], unit="us")
    except (OverflowError, ValueError) as error:
        raise ValueError("Flow duration cannot be represented safely as an interval.") from error
    features["Protocol"] = metadata.protocol.astype(str)
    targets = labels.str.removesuffix(" - Attempted").copy()
    if protocol.attempted_policy == "observed-behaviour":
        targets.loc[attempted] = "BENIGN"
    targets = targets.loc[~bad].rename("attack_category")
    return PreparedBatch(features, targets.ne("BENIGN").astype(int).rename("binary_label"), targets,
                         metadata, quarantine)


def feature_fingerprints(features: pd.DataFrame, protocol: CICProtocol) -> pd.Series:
    """Label-independent SHA-256 of ordered float64 bytes, with canonical signed zero."""
    if tuple(features.columns) != protocol.feature_columns:
        raise ValueError("Feature fingerprint schema/order mismatch.")
    try:
        values = features.to_numpy(dtype="<f8", copy=True)
    except (ValueError, TypeError) as error:
        raise ValueError("Fingerprint features must have a numeric representation.") from error
    if not np.isfinite(values).all():
        raise ValueError("Non-finite features cannot be fingerprinted.")
    values[values == 0] = 0.0
    prefix = (PROTOCOL_VERSION + "\0" + "\0".join(protocol.feature_columns)).encode()
    return pd.Series([hashlib.sha256(prefix + row.tobytes()).hexdigest() for row in values],
                     index=features.index, name="feature_group", dtype=object)


def make_preprocessor(protocol: CICProtocol) -> ColumnTransformer:
    """Return an unfitted transformer. A future runner must fit it on retained fitting rows only."""
    return ColumnTransformer([
        ("numeric", StandardScaler(), [name for name in protocol.feature_columns if name != "Protocol"]),
        ("protocol", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Protocol"]),
    ], remainder="drop", sparse_threshold=0)
