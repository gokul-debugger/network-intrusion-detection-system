"""Binary row and dependency-group-balanced metrics for the isolated CIC study."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score


def group_weights(groups: pd.Series) -> np.ndarray:
    """Equal mass per group, normalized to mean one; mixed-label groups are allowed."""
    if groups.empty or groups.isna().any() or not groups.index.is_unique:
        raise ValueError("Groups must be nonempty, complete and uniquely indexed.")
    sizes = groups.map(groups.value_counts()).to_numpy(dtype=float)
    return len(groups) / (groups.nunique() * sizes)


def validate_predictions(actual: pd.Series, probability: pd.Series, groups: pd.Series):
    if (actual.empty or not actual.index.equals(probability.index) or not actual.index.equals(groups.index)
            or not actual.index.is_unique or not actual.isin([0, 1]).all()):
        raise ValueError("Binary targets, probabilities and groups must be complete and exactly aligned.")
    values = probability.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    return actual.to_numpy(dtype=int), values, group_weights(groups)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _metrics(y, p, threshold, weights=None):
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1], sample_weight=weights).ravel()
    both = len(np.unique(y)) == 2
    return {"confusion": {name: float(value) if weights is not None else int(value)
            for name, value in zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))},
            "accuracy": _ratio(tp + tn, tp + tn + fp + fn), "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "false_positive_rate": _ratio(fp, fp + tn),
            "average_precision": float(average_precision_score(y, p, sample_weight=weights)) if both else None,
            "roc_auc": float(roc_auc_score(y, p, sample_weight=weights)) if both else None}


def binary_report(actual: pd.Series, probability: pd.Series, groups: pd.Series, *, threshold: float,
                  categories: pd.Series | None = None) -> dict:
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1].")
    y, p, weights = validate_predictions(actual, probability, groups)
    sizes = groups.value_counts()
    result = {"rows": len(y), "groups": len(sizes), "threshold": float(threshold),
              "row_metrics": _metrics(y, p, threshold), "group_balanced_metrics": _metrics(y, p, threshold, weights),
              "group_support": {"benign_groups": int(groups.loc[actual.eq(0)].nunique()),
                  "attack_groups": int(groups.loc[actual.eq(1)].nunique()),
                  "mixed_target_groups": int(pd.DataFrame({"group": groups, "target": y}).groupby("group").target.nunique().gt(1).sum()),
                  "largest_group_rows": int(sizes.max()), "largest_group_row_fraction": float(sizes.max() / len(y))},
              "weighting": "Each dependency group has equal total mass; weighted confusion values are not row counts.",
              "uncertainty": "No independent-row confidence intervals or bootstrap estimates are computed."}
    if categories is not None:
        if not categories.index.equals(actual.index) or categories.isna().any() or actual.ne(categories.ne("BENIGN").astype(int)).any():
            raise ValueError("Attack categories must align with the chosen binary target definition.")
        result["per_category"] = {}
        for name in sorted(categories.unique()):
            keep = categories.eq(name).to_numpy()
            positive = p[keep] >= threshold
            result["per_category"][name] = {"rows": int(keep.sum()), "groups": int(groups.loc[keep].nunique()),
                "measure": "false_positive_rate" if name == "BENIGN" else "attack_detection_recall",
                "row_rate": float(positive.mean()), "group_balanced_rate": float(np.average(positive, weights=weights[keep]))}
    return result


def select_threshold(actual: pd.Series, probability: pd.Series, groups: pd.Series) -> tuple[float, pd.DataFrame]:
    """Validation-only group-balanced F1; ties prefer near 0.5, then higher cutoffs."""
    y, p, weights = validate_predictions(actual, probability, groups)
    if set(y) != {0, 1}:
        raise ValueError("Validation selection requires both binary classes.")
    precision, recall, thresholds = precision_recall_curve(y, p, sample_weight=weights, drop_intermediate=False)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros_like(thresholds), where=precision[:-1] + recall[:-1] > 0)
    curve = pd.DataFrame({"threshold": thresholds, "precision": precision[:-1], "recall": recall[:-1], "f1": f1})
    default = _metrics(y, p, .5, weights)
    curve = pd.concat([curve, pd.DataFrame([{"threshold": .5, **{name: default[name] if default[name] is not None else 0.
                                      for name in ("precision", "recall", "f1")}}])], ignore_index=True)
    curve = curve.drop_duplicates("threshold").sort_values("threshold")
    best = curve.loc[np.isclose(curve.f1, curve.f1.max(), rtol=0, atol=1e-14)].copy()
    best["distance"] = (best.threshold - .5).abs()
    selected = float(best.sort_values(["distance", "threshold"], ascending=[True, False]).iloc[0].threshold)
    curve["selected"] = curve.threshold.eq(selected)
    return selected, curve.reset_index(drop=True)
