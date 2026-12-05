import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.cicids2017_metrics import binary_report, group_weights, select_threshold


def series(values):
    return pd.Series(values, index=[f"r{i}" for i in range(len(values))])


def test_each_group_has_equal_total_mass_even_when_sizes_differ():
    groups = series(["large"] * 100 + ["small"])
    weights = pd.Series(group_weights(groups), index=groups.index)
    assert weights.mean() == pytest.approx(1)
    assert weights.groupby(groups).sum().nunique() == 1


def test_group_balanced_f1_is_not_row_f1():
    y = series([1] * 100 + [1, 0])
    p = series([.9] * 100 + [.1, .9])
    g = series(["large"] * 100 + ["small-attack", "benign"])
    report = binary_report(y, p, g, threshold=.5)
    assert report["row_metrics"]["f1"] > .98
    assert report["group_balanced_metrics"]["f1"] == pytest.approx(.5)
    assert report["group_support"]["largest_group_rows"] == 100


def test_replication_inside_one_group_does_not_change_balanced_metrics():
    y, p, g = series([1, 0, 1]), series([.8, .7, .2]), series(["a", "b", "c"])
    expected = binary_report(y, p, g, threshold=.5)["group_balanced_metrics"]
    repeated = binary_report(series([1] * 100 + [0, 1]), series([.8] * 100 + [.7, .2]),
                             series(["a"] * 100 + ["b", "c"]), threshold=.5)["group_balanced_metrics"]
    for key in ("precision", "recall", "f1", "roc_auc", "average_precision"):
        assert repeated[key] == pytest.approx(expected[key])


def test_threshold_selection_matches_exhaustive_weighted_reference():
    y, p, g = series([0, 1, 1, 0, 1, 0]), series([.1, .3, .9, .7, .6, .2]), series(["a", "b", "b", "c", "d", "e"])
    threshold, curve = select_threshold(y, p, g)
    scores = {t: f1_score(y, p.ge(t), sample_weight=group_weights(g)) for t in [*p.unique(), .5]}
    assert scores[threshold] == pytest.approx(max(scores.values()))
    assert curve.selected.sum() == 1 and .5 in set(curve.threshold)
    for row in curve.itertuples():
        assert row.f1 == pytest.approx(scores[row.threshold])


def test_constant_probability_tie_prefers_default_cutoff():
    threshold, _ = select_threshold(series([0, 1]), series([.7, .7]), series(["a", "b"]))
    assert threshold == .5


def test_single_class_metrics_and_empty_predictions_are_explicit():
    report = binary_report(series([0, 0]), series([.1, .2]), series(["a", "b"]), threshold=.5)
    assert report["row_metrics"]["precision"] is None
    assert report["row_metrics"]["recall"] is None
    assert report["row_metrics"]["roc_auc"] is None
    assert report["row_metrics"]["average_precision"] is None
    with pytest.raises(ValueError, match="both"):
        select_threshold(series([0, 0]), series([.1, .2]), series(["a", "b"]))


def test_mixed_target_groups_and_per_category_detection_rates():
    y, p, g = series([0, 1, 1]), series([.9, .8, .1]), series(["a", "a", "b"])
    report = binary_report(y, p, g, threshold=.5, categories=series(["BENIGN", "Botnet", "Botnet"]))
    assert report["group_support"]["mixed_target_groups"] == 1
    assert report["per_category"]["BENIGN"]["row_rate"] == 1
    assert report["per_category"]["Botnet"]["row_rate"] == .5
    assert report["per_category"]["Botnet"]["group_balanced_rate"] == pytest.approx(1/3)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -.1, 1.1])
def test_invalid_probabilities_fail(bad):
    with pytest.raises(ValueError, match="Probabilities"):
        binary_report(series([0, 1]), series([.5, bad]), series(["a", "b"]), threshold=.5)


@pytest.mark.parametrize("threshold", [np.nan, -1, 2])
def test_invalid_thresholds_fail(threshold):
    with pytest.raises(ValueError, match="Threshold"):
        binary_report(series([0, 1]), series([.1, .9]), series(["a", "b"]), threshold=threshold)


def test_misaligned_duplicate_missing_and_inconsistent_inputs_fail():
    y, p, g = series([0, 1]), series([.1, .9]), series(["a", "b"])
    with pytest.raises(ValueError, match="aligned"):
        binary_report(y, p.iloc[::-1], g, threshold=.5)
    with pytest.raises(ValueError, match="Groups"):
        binary_report(y, p, series(["a", None]), threshold=.5)
    with pytest.raises(ValueError, match="categories"):
        binary_report(y, p, g, threshold=.5, categories=series(["Botnet", "BENIGN"]))
    with pytest.raises(ValueError):
        group_weights(pd.Series(["a", "b"], index=[0, 0]))
