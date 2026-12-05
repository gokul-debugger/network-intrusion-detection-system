"""Opt-in, write-once binary evaluation of the frozen CIC-IDS2017 cohort."""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.cicids2017 import (CICProtocol, PROTOCOL_VERSION, SOURCE_DATES, SOURCE_LABELS,
                           feature_fingerprints, iter_source_chunks, make_preprocessor, prepare_chunk)
from src.cicids2017_metrics import binary_report, group_weights, select_threshold
from src.cicids2017_protocol import partition_support


EVALUATION_VERSION = "cicids2017-binary-v1-draft"
SOURCE_PATHS = ("src/cicids2017.py", "src/cicids2017_protocol.py", "src/cicids2017_metrics.py",
                "src/cicids2017_binary.py", "scripts/evaluate_cicids2017.py", "docs/cicids2017_release.json",
                "docs/cicids2017_binary.md", "requirements-cicids2017.txt",
                "tests/test_cicids2017_binary.py", "tests/test_cicids2017_metrics.py")
MEMBERSHIP_COLUMNS = ("source_file", "timestamp_utc", "flow_end_utc", "raw_label", "attack_category", "binary_label",
                      "nominal_partition", "partition", "feature_group", "related_flow_group", "dependency_group")


@dataclass(frozen=True)
class BinaryProtocol:
    attempted_policy: str
    workers: int = 2
    include_lightgbm: bool = True
    seed: int = 42

    def __post_init__(self):
        CICProtocol(attempted_policy=self.attempted_policy)
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers not in (1, 2):
            raise ValueError("Use one or two CPU workers.")
        if (not isinstance(self.include_lightgbm, bool) or isinstance(self.seed, bool)
                or not isinstance(self.seed, int) or self.seed != 42):
            raise ValueError("LightGBM inclusion must be explicit and this protocol freezes seed 42.")


def digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _safe_artifact(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name or not relative.parts:
        raise ValueError("Unsafe frozen artifact path.")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("Frozen artifacts must not follow symbolic links.")
    return path


def validate_destination(output: Path, project_root: Path, study: Path, raw: Path) -> Path:
    original = output.absolute()
    if any(path.is_symlink() for path in (original, *original.parents)):
        raise ValueError("Output must not follow symbolic links.")
    output = original.resolve()
    if output.exists():
        raise FileExistsError("A study is write-once; choose a new output directory.")
    for protected in (project_root.resolve(), study.resolve(), raw.resolve()):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Output must be outside the repository, frozen study and raw-data directories.")
    return output


def load_frozen_study(study: Path, expected_membership_sha256: str, project_root: Path) -> tuple[pd.DataFrame, dict, dict]:
    study = study.resolve()
    complete_path = study / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    if complete.get("training_executed") is not False:
        raise ValueError("Expected a completed, non-training preparation study.")
    entries = complete["artifacts"]
    required = {"membership.parquet", "input_manifest.json", "audit_report.json", "quarantine.json"}
    if not required <= set(entries) or entries["membership.parquet"]["sha256"] != expected_membership_sha256:
        raise ValueError("Frozen membership does not match the explicitly approved SHA-256.")
    for name, entry in entries.items():
        path = _safe_artifact(study, name)
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Frozen artifact identity mismatch: {name}.")
    manifest = json.loads((study / "input_manifest.json").read_text())
    release = json.loads((project_root / "docs/cicids2017_release.json").read_text())
    if (manifest["protocol"] != PROTOCOL_VERSION or manifest["release"] != release
            or manifest["policy"] != asdict(CICProtocol(attempted_policy="observed-behaviour"))):
        raise ValueError("Frozen source release or primary membership policy differs from this protocol.")
    for name in ("src/cicids2017.py", "src/cicids2017_protocol.py"):
        if digest(project_root / name) != manifest["code_sha256"][name]:
            raise ValueError("Preparation implementation differs from the audited implementation.")
    audit = json.loads((study / "audit_report.json").read_text())
    if not audit["primary_label_support"]["binary_ready"] or any(
        value != 0 for name, value in audit["independent_checks"].items() if name != "rows_read_back"
    ):
        raise ValueError("The frozen membership audit did not pass its binary/overlap gate.")
    frame = pd.read_parquet(study / "membership.parquet", columns=list(MEMBERSHIP_COLUMNS))
    if (frame.empty or not frame.index.is_unique or frame.isna().any().any()
            or len(frame) != audit["prepared_rows"] or not frame.raw_label.isin(SOURCE_LABELS).all()):
        raise ValueError("Incomplete or malformed frozen membership.")
    roles = dict(zip(SOURCE_DATES, ("fit", "fit", "fit", "validation", "test")))
    if (not frame.nominal_partition.eq(frame.source_file.map(roles)).all()
            or not (frame.partition.eq("purged") | frame.partition.eq(frame.nominal_partition)).all()):
        raise ValueError("Frozen membership must preserve the declared capture-day roles.")
    derived = frame.raw_label.str.removesuffix(" - Attempted").mask(frame.raw_label.str.endswith(" - Attempted"), "BENIGN")
    if not frame.attack_category.eq(derived).all() or not frame.binary_label.eq(derived.ne("BENIGN").astype(int)).all():
        raise ValueError("Frozen primary targets disagree with the recorded source labels.")
    for column in ("feature_group", "related_flow_group", "dependency_group"):
        retained = frame.loc[frame.partition.ne("purged")]
        if retained.groupby(column).partition.nunique().gt(1).any():
            raise ValueError("Frozen retained partitions have overlapping groups.")
    if not partition_support(frame, frame.binary_label, frame.attack_category)["binary_ready"]:
        raise ValueError("Each retained binary partition must contain both classes.")
    if frame.partition.value_counts().to_dict() != audit["actual_rows"]:
        raise ValueError("Frozen partition counts disagree with the audit.")
    return frame, manifest, complete


def candidate_estimators(protocol: BinaryProtocol) -> dict:
    candidates = {"Prior baseline": DummyClassifier(strategy="prior"),
                  "Logistic Regression": LogisticRegression(max_iter=400, solver="lbfgs", random_state=protocol.seed)}
    if protocol.include_lightgbm:
        try:
            from lightgbm import LGBMClassifier
        except (ImportError, OSError) as error:
            raise RuntimeError("Requested LightGBM cannot load; install requirements-cicids2017.txt and OpenMP, or explicitly disable it.") from error
        for leaves in (15, 31):
            candidates[f"LightGBM {leaves} leaves"] = LGBMClassifier(
                n_estimators=200, learning_rate=.05, num_leaves=leaves, max_depth=8, min_child_samples=50,
                max_bin=63, n_jobs=protocol.workers, random_state=protocol.seed,
                deterministic=True, force_col_wise=True, verbosity=-1)
    return candidates


def _targets(frame: pd.DataFrame, protocol: BinaryProtocol) -> pd.Series:
    result = frame.raw_label.str.removesuffix(" - Attempted")
    if protocol.attempted_policy == "observed-behaviour":
        result = result.mask(frame.raw_label.str.endswith(" - Attempted"), "BENIGN")
    return result.rename("attack_category")


def load_partition(role: str, membership: pd.DataFrame, raw: Path, release: dict, protocol: BinaryProtocol) -> pd.DataFrame:
    """Reconstruct predictors only for the requested role and verify every retained vector."""
    if role not in ("fit", "validation", "test"):
        raise ValueError("Unknown binary partition.")
    selected = membership.loc[membership.partition.eq(role)]
    if selected.empty:
        raise ValueError("Cannot load an empty partition.")
    policy = CICProtocol(attempted_policy=protocol.attempted_policy)
    pieces = []
    for name in SOURCE_DATES:
        if name not in set(selected.source_file):
            continue
        identity = release["files"][name]
        for offset, frame in iter_source_chunks(raw / name, expected_sha256=identity["sha256"], expected_rows=identity["rows"]):
            batch = prepare_chunk(frame, source_file=name, row_offset=offset, protocol=policy)
            if not batch.features.index.isin(membership.index).all():
                raise ValueError("Prepared rows are absent from the frozen membership.")
            ids = batch.features.index.intersection(selected.index, sort=False)
            features = batch.features.loc[ids]
            if not feature_fingerprints(features, policy).eq(selected.loc[ids, "feature_group"]).all():
                raise ValueError("Reconstructed predictors disagree with frozen fingerprints.")
            if not batch.metadata.loc[ids, "raw_label"].eq(selected.loc[ids, "raw_label"]).all():
                raise ValueError("Reconstructed source labels disagree with frozen membership.")
            pieces.append(features)
    result = pd.concat(pieces)
    if not result.index.is_unique or set(result.index) != set(selected.index):
        raise ValueError("Reconstructed partition has missing, duplicate or extra rows.")
    return result.reindex(selected.index)


def attack_probability(model, values, index) -> pd.Series:
    classes = np.asarray(model.classes_)
    if set(classes) != {0, 1} or classes.shape != (2,):
        raise ValueError("Estimator must expose both binary classes.")
    probability = np.asarray(model.predict_proba(values), dtype=float)
    if (probability.shape != (len(index), 2) or not np.isfinite(probability).all()
            or (probability < 0).any() or (probability > 1).any() or not np.allclose(probability.sum(axis=1), 1)):
        raise ValueError("Estimator returned invalid binary probabilities.")
    return pd.Series(probability[:, np.flatnonzero(classes == 1)[0]], index=index, name="attack_probability")


def make_plan(study: Path, raw: Path, output: Path, project_root: Path, expected_membership_sha256: str,
              protocol: BinaryProtocol) -> tuple[dict, pd.DataFrame]:
    output = validate_destination(output, project_root, study, raw)
    membership, manifest, complete = load_frozen_study(study, expected_membership_sha256, project_root)
    raw_hashes = {}
    for name, identity in manifest["release"]["files"].items():
        path = _safe_artifact(raw.resolve(), name)
        raw_hashes[name] = digest(path)
        if path.stat().st_size != identity["bytes"] or raw_hashes[name] != identity["sha256"]:
            raise ValueError("Raw capture differs from the frozen release.")
    sources = {name: digest(project_root / name) for name in SOURCE_PATHS}
    candidates = candidate_estimators(protocol)
    packages = {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib", "threadpoolctl")}
    if protocol.include_lightgbm:
        packages["lightgbm"] = version("lightgbm")
    plan = {"evaluation_version": EVALUATION_VERSION, "protocol": asdict(protocol),
            "membership_sha256": expected_membership_sha256, "completion_sha256": digest(study / "COMPLETE.json"),
            "raw_sha256": raw_hashes, "source_sha256": sources, "python": platform.python_version(), "packages": packages,
            "release": manifest["release"], "frozen_artifacts": complete["artifacts"],
            "candidates": {name: model.get_params(deep=False) for name, model in candidates.items()},
            "output": str(output), "selection_metric": "validation dependency-group-balanced F1",
            "fit_weighting": "Equal total mass per fitting dependency group; weights normalized to mean one. No extra class balancing.",
            "execution": "Verification only unless --execute is explicitly supplied.", "training_executed": False}
    return plan, membership


def _check_identities(plan, study, raw, project_root):
    if digest(study / "COMPLETE.json") != plan["completion_sha256"] or digest(study / "membership.parquet") != plan["membership_sha256"]:
        raise ValueError("Frozen membership changed during evaluation.")
    for name, entry in plan["frozen_artifacts"].items():
        path = _safe_artifact(study.resolve(), name)
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError("A frozen preparation artifact changed during evaluation.")
    if any(digest(raw / name) != value for name, value in plan["raw_sha256"].items()):
        raise ValueError("Raw source changed during evaluation.")
    if any(digest(project_root / name) != value for name, value in plan["source_sha256"].items()):
        raise ValueError("Evaluation implementation changed during execution.")


def _reports(frame, probability, protocol, threshold):
    categories = _targets(frame, protocol)
    actual = categories.ne("BENIGN").astype(int)
    return {"selected_threshold": binary_report(actual, probability, frame.dependency_group, threshold=threshold, categories=categories),
            "default_0_5": binary_report(actual, probability, frame.dependency_group, threshold=.5, categories=categories)}


def build_evaluation(study: Path, raw: Path, output: Path, project_root: Path, expected_membership_sha256: str,
                     protocol: BinaryProtocol) -> Path:
    """Explicit execution entry point. The CLI never calls this in verification-only mode."""
    plan, membership = make_plan(study, raw, output, project_root, expected_membership_sha256, protocol)
    output = Path(plan["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    write_json(output / "plan.json", plan)
    fit_rows = membership.loc[membership.partition.eq("fit")]
    validation_rows = membership.loc[membership.partition.eq("validation")]
    fit_targets = _targets(fit_rows, protocol).ne("BENIGN").astype(int)
    validation_targets = _targets(validation_rows, protocol).ne("BENIGN").astype(int)
    weights = group_weights(fit_rows.dependency_group)
    preprocessing = make_preprocessor(CICProtocol(attempted_policy=protocol.attempted_policy))
    with threadpool_limits(limits=protocol.workers):
        # Fit the transformer once on fitting rows; no candidate sees validation in fit().
        features = load_partition("fit", membership, raw, plan["release"], protocol)
        fitting = preprocessing.fit_transform(features)
        del features
        release = plan["release"]
        features = load_partition("validation", membership, raw, release, protocol)
        validation = preprocessing.transform(features)
        del features
        gc.collect()
        best, selection = None, []
        for name, model in candidate_estimators(protocol).items():
            print(f"CIC binary: fitting {name} on retained fitting rows only...", flush=True)
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("always")
                model.fit(fitting, fit_targets, sample_weight=weights)
            eligible = not any(issubclass(note.category, ConvergenceWarning) for note in notes)
            probability = attack_probability(model, validation, validation_rows.index)
            threshold, curve = select_threshold(validation_targets, probability, validation_rows.dependency_group)
            reports = _reports(validation_rows, probability, protocol, threshold)
            score = reports["selected_threshold"]["group_balanced_metrics"]["f1"]
            row = {"model": name, "threshold": threshold, "eligible": eligible, "validation": reports,
                   "warnings": [{"category": note.category.__name__, "message": str(note.message)} for note in notes]}
            selection.append(row)
            candidate_id = f"candidate_{len(selection):02d}"
            curve.to_csv(output / f"{candidate_id}_validation_thresholds.csv", index=False, float_format="%.17g")
            pd.DataFrame({"actual": validation_targets, "probability": probability,
                          "dependency_group": validation_rows.dependency_group}).to_parquet(output / f"{candidate_id}_validation_predictions.parquet")
            key = (-score, len(selection))
            if eligible and (best is None or key < best[0]):
                best = key, name, model, threshold
        if best is None:
            raise ValueError("No converged binary candidate can be selected.")
        _, name, model, threshold = best
        write_json(output / "selection.json", {"selected_model": name, "threshold": threshold, "candidates": selection,
                    "baseline_won": name == "Prior baseline", "refit_on_validation": False})
        pipeline = Pipeline([("preprocessor", preprocessing), ("model", model)])
        joblib.dump(pipeline, output / "selected_pipeline.joblib")
        _check_identities(plan, study, raw, project_root)
        frozen = {"selected_model": name, "threshold": threshold, "membership_sha256": plan["membership_sha256"],
                  "selection_sha256": digest(output / "selection.json"), "pipeline_sha256": digest(output / "selected_pipeline.joblib"),
                  "rule": "Probability for classes_ == 1 >= threshold; bare predict() does not apply this cutoff."}
        write_json(output / "SELECTION_FROZEN.json", frozen)
        marker_hash = digest(output / "SELECTION_FROZEN.json")
        del fitting, validation, fit_rows, validation_rows, weights, fit_targets, validation_targets
        gc.collect()
        # Test predictors are reconstructed only after model and threshold artifacts are frozen.
        test_rows = membership.loc[membership.partition.eq("test")]
        features = load_partition("test", membership, raw, release, protocol)
        probability = attack_probability(pipeline, features, test_rows.index)
        del features
        test_report = _reports(test_rows, probability, protocol, threshold)
        write_json(output / "test_metrics.json", test_report)
        pd.DataFrame({"actual": _targets(test_rows, protocol).ne("BENIGN").astype(int), "probability": probability,
                      "dependency_group": test_rows.dependency_group}).to_parquet(output / "test_predictions.parquet")
    _check_identities(plan, study, raw, project_root)
    if (digest(output / "SELECTION_FROZEN.json") != marker_hash or digest(output / "selection.json") != frozen["selection_sha256"]
            or digest(output / "selected_pipeline.joblib") != frozen["pipeline_sha256"]):
        raise ValueError("Selection artifacts changed during test evaluation.")
    for name in SOURCE_PATHS:
        target = output / "source_code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((project_root / name).read_bytes())
    write_json(output / "COMPLETE.json", {"evaluation_version": EVALUATION_VERSION, "completed_utc": datetime.now(UTC).isoformat(),
               "training_executed": True, "automatic_promotion": False,
               "files_sha256": {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob("*")) if path.is_file()}})
    return output
