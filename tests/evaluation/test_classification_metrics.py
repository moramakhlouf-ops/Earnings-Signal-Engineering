import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.evaluation.classification_metrics import compute_classification_metrics, delong_test_vs_chance


def test_compute_classification_metrics_matches_hand_computed_values():
    # Verified by direct computation before writing this test:
    # positives (label=1): proba 0.9, 0.4. negatives (label=0): proba 0.3, 0.6.
    # AUC = P(random positive score > random negative score), ties get half credit:
    #   (0.9,0.3)->1  (0.9,0.6)->1  (0.4,0.3)->1  (0.4,0.6)->0  => 3/4 = 0.75
    # predicted_label thresholds proba at 0.5: [1, 0, 0, 1]
    # confusion matrix (rows=true [0,1], cols=pred [0,1]): TN=1 FP=1 / FN=1 TP=1
    # precision = TP/(TP+FP) = 1/2 = 0.5; recall = TP/(TP+FN) = 1/2 = 0.5
    # F1 = 2*0.5*0.5/(0.5+0.5) = 0.5
    label = pd.Series([1, 1, 0, 0])
    predicted_proba = pd.Series([0.9, 0.4, 0.3, 0.6])
    predicted_label = pd.Series([1, 0, 0, 1])

    result = compute_classification_metrics(label, predicted_proba, predicted_label)

    assert abs(result["auc"] - 0.75) < 1e-9
    assert abs(result["f1"] - 0.5) < 1e-9
    assert abs(result["precision"] - 0.5) < 1e-9
    assert abs(result["recall"] - 0.5) < 1e-9
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    # log_loss/brier_score cross-checked directly against sklearn's own functions,
    # not hand-computed (they're thin wrappers, not independently reimplemented math).
    assert abs(result["log_loss"] - log_loss(label, predicted_proba)) < 1e-9
    assert abs(result["brier_score"] - brier_score_loss(label, predicted_proba)) < 1e-9


def test_delong_test_reports_significant_when_classes_are_well_separated():
    # Overlapping-but-separable distributions (AUC ~0.76, not 1.0) -- deliberately NOT
    # perfectly separated, so this exercises the real closed-form formula, not the
    # perfect-separation guard. Final review found the original fixture (normal(0.8,0.1)
    # vs normal(0.2,0.1)) accidentally achieved exact AUC=1.0 in practice, so this test
    # only ever exercised the guard path despite its name -- the guard has its own
    # dedicated test below.
    rng = np.random.default_rng(0)
    n = 200
    label = pd.Series([1] * n + [0] * n)
    predicted_proba = pd.Series(np.concatenate([
        rng.normal(0.6, 0.2, n), rng.normal(0.4, 0.2, n),
    ]))

    z, p_value = delong_test_vs_chance(label, predicted_proba)

    assert z not in (float("inf"), float("-inf"))  # the real formula, not the guard
    assert z > 0  # AUC is above 0.5
    assert p_value < 0.001


def test_delong_test_reports_not_significant_when_scores_are_random_noise():
    rng = np.random.default_rng(1)
    n = 200
    label = pd.Series(rng.integers(0, 2, 2 * n))
    predicted_proba = pd.Series(rng.uniform(0, 1, 2 * n))  # unrelated to label

    z, p_value = delong_test_vs_chance(label, predicted_proba)

    assert p_value > 0.05


def test_delong_standard_error_agrees_with_a_bootstrap_reference():
    # Independent cross-check: resample (label, score) pairs with replacement and
    # recompute AUC each time via sklearn directly; the spread of those bootstrap AUCs
    # should roughly match DeLong's closed-form standard error, verifying the hand-rolled
    # algorithm isn't just internally self-consistent but numerically correct.
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(2)
    n = 100
    label = np.array([1] * n + [0] * n)
    scores = np.concatenate([rng.normal(0.7, 0.2, n), rng.normal(0.3, 0.2, n)])

    from src.evaluation.classification_metrics import delong_auc_variance
    _, delong_var = delong_auc_variance(label, scores)
    delong_se = delong_var ** 0.5

    bootstrap_aucs = []
    idx = np.arange(2 * n)
    for _ in range(500):
        sample = rng.choice(idx, size=2 * n, replace=True)
        y, s = label[sample], scores[sample]
        if len(set(y)) < 2:
            continue
        bootstrap_aucs.append(roc_auc_score(y, s))
    bootstrap_se = np.std(bootstrap_aucs, ddof=1)

    assert abs(delong_se - bootstrap_se) / bootstrap_se < 0.35


def test_delong_test_handles_perfect_separation_without_a_divide_by_zero_warning():
    # A perfectly separated classifier (every positive score beats every negative
    # score) makes DeLong's variance estimate exactly 0 -- a real, reachable edge
    # case (caught via a RuntimeWarning during this task's own GREEN run on a
    # well-separated-but-still-random fixture), not a hypothetical one.
    import warnings

    label = pd.Series([1, 1, 1, 0, 0, 0])
    predicted_proba = pd.Series([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z, p_value = delong_test_vs_chance(label, predicted_proba)

    assert z == float("inf")
    assert p_value == 0.0


def test_delong_test_does_not_underflow_the_p_value_for_a_large_finite_z():
    # A real bug caught on the actual full-universe run: `2*(1-norm.cdf(abs(z)))`
    # underflows to exactly 0.0 once z is large enough (the real run's z values were
    # 8.31 and 10.20, both reported as p=0.0 -- not a valid p-value for a project
    # table). `norm.sf` (the survival function) stays numerically accurate in the tail
    # where `1 - cdf` loses all precision. Construct data whose z is large but finite
    # (not the perfect-separation guard) to pin the real underflow-prone code path.
    rng = np.random.default_rng(3)
    n = 200
    label = pd.Series([1] * n + [0] * n)
    # Strong but imperfect separation -- large z (of the same order as the real run's
    # 8-10), not infinite. Verified by direct computation before writing this test:
    # this exact fixture gives z=8.85 (finite, not the perfect-separation guard).
    predicted_proba = pd.Series(np.concatenate([
        rng.normal(0.6, 0.25, n), rng.normal(0.4, 0.25, n),
    ]))

    z, p_value = delong_test_vs_chance(label, predicted_proba)

    assert z not in (float("inf"), float("-inf"))
    assert z > 8  # comparable magnitude to the real run's z values
    assert p_value > 0.0  # must not underflow to exactly 0
