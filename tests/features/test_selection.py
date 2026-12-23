import numpy as np
import pandas as pd

from src.features.selection import filter_by_correlation, prune_by_importance


def test_filter_by_correlation_drops_the_weaker_of_a_near_duplicate_pair():
    # Verified before writing this test: 'a' and 'b' are near-duplicates (correlation
    # ~0.9999); labels are constructed FROM 'b', so 'b' has the stronger target
    # correlation and must be kept, 'a' dropped. 'c' is independent of both.
    rng = np.random.default_rng(0)
    n = 200
    base = rng.normal(size=n)
    features = pd.DataFrame({
        "a": base + rng.normal(scale=0.01, size=n),
        "b": base + rng.normal(scale=0.01, size=n),
        "c": rng.normal(size=n),
    })
    labels = pd.Series((features["b"] * 2 + rng.normal(scale=0.5, size=n) > 0).astype(float))

    kept, drop_log = filter_by_correlation(features, ["a", "b", "c"], labels, threshold=0.95)

    assert kept == ["b", "c"]
    assert len(drop_log) == 1
    assert drop_log[0]["dropped"] == "a"
    assert drop_log[0]["reason"] == "correlation"
    assert drop_log[0]["redundant_with"] == "b"
    assert drop_log[0]["correlation"] > 0.95


def test_filter_by_correlation_keeps_everything_below_threshold():
    rng = np.random.default_rng(1)
    n = 100
    features = pd.DataFrame({
        "x": rng.normal(size=n), "y": rng.normal(size=n), "z": rng.normal(size=n),
    })
    labels = pd.Series((features["x"] > 0).astype(float))

    kept, drop_log = filter_by_correlation(features, ["x", "y", "z"], labels, threshold=0.95)

    assert kept == ["x", "y", "z"]
    assert drop_log == []


def test_filter_by_correlation_ignores_rows_with_nan_labels():
    # This test must DISCRIMINATE correct NaN-row exclusion from a buggy
    # implementation that forgets to filter — not just reproduce the same numbers
    # two ways. pandas' own .corr()/.corrwith() already pairwise-drop NaN *targets*
    # automatically, so a target-correlation-only fixture can pass even with the
    # `labels.notna()` filter removed entirely (verified this the hard way: an
    # earlier version of this test did exactly that and a code reviewer caught it
    # by constructing the unfiltered variant and showing it produced identical
    # output). The PAIRWISE feature-feature correlation (a vs b) does NOT depend on
    # labels at all, so it's the only way to build a fixture where "filtered to
    # valid rows" and "used all rows regardless of NaN labels" produce DIFFERENT
    # outcomes: the first 50 rows (NaN-labeled) have 'a' and 'b' fully independent;
    # the last 150 (valid-labeled) rows have 'a' and 'b' as tight near-duplicates.
    # Verified directly against pandas .corr() on this exact fixture before writing
    # this test: filtered-to-valid pair corr(a,b) = 0.9673 (> 0.95, triggers a
    # drop); using all 200 rows unfiltered, pair corr(a,b) = 0.7609 (< 0.95, would
    # NOT trigger a drop) — a real, not cosmetic, difference in outcome. Target
    # correlation on the valid rows: corr(a,y)=0.7639, corr(b,y)=0.7773, so 'b'
    # (the stronger) survives and 'a' is dropped — also independently verified
    # against the real filter_by_correlation implementation before committing this
    # fix.
    rng = np.random.default_rng(1)
    n_nan, n_valid = 50, 150

    a_nan_part = rng.normal(size=n_nan)
    b_nan_part = rng.normal(size=n_nan)

    base = rng.normal(size=n_valid)
    a_valid_part = base + rng.normal(scale=0.28, size=n_valid)
    b_valid_part = base + rng.normal(scale=0.01, size=n_valid)

    features = pd.DataFrame({
        "a": np.concatenate([a_nan_part, a_valid_part]),
        "b": np.concatenate([b_nan_part, b_valid_part]),
    })
    labels_valid = pd.Series((base > 0).astype(float))
    labels = pd.Series([np.nan] * n_nan + list(labels_valid))

    kept, drop_log = filter_by_correlation(features, ["a", "b"], labels, threshold=0.95)

    assert kept == ["b"]
    assert len(drop_log) == 1
    assert drop_log[0]["dropped"] == "a"
    assert drop_log[0]["redundant_with"] == "b"


MODEL_PARAMS = {"max_depth": 4, "n_estimators": 100, "learning_rate": 0.1, "random_state": 42}


def test_prune_by_importance_drops_a_pure_noise_feature():
    # Verified before writing this test: with a feature perfectly determining the
    # label and a second feature that's pure noise, XGBoost assigns the noise
    # feature exactly 0.0 importance — well below 1% of the strong feature's max.
    rng = np.random.default_rng(1)
    n = 400
    strong = rng.normal(size=n)
    noise = rng.normal(size=n)
    labels = pd.Series((strong > 0).astype(float))
    features = pd.DataFrame({"strong_signal": strong, "pure_noise": noise})

    kept, drop_log, model = prune_by_importance(
        features, ["strong_signal", "pure_noise"], labels,
        train_split_fraction=0.8, model_params=MODEL_PARAMS, importance_threshold_pct=1.0,
    )

    assert kept == ["strong_signal"]
    assert len(drop_log) == 1
    assert drop_log[0]["dropped"] == "pure_noise"
    assert drop_log[0]["reason"] == "low_importance"


def test_prune_by_importance_keeps_all_comparably_useful_features():
    rng = np.random.default_rng(3)
    n = 400
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    labels = pd.Series(((a + b) > 0).astype(float))
    features = pd.DataFrame({"a": a, "b": b})

    kept, drop_log, model = prune_by_importance(
        features, ["a", "b"], labels,
        train_split_fraction=0.8, model_params=MODEL_PARAMS, importance_threshold_pct=1.0,
    )

    assert set(kept) == {"a", "b"}
    assert drop_log == []


def test_prune_by_importance_threshold_is_relative_not_absolute():
    # This test must DISCRIMINATE "1% of max importance" (spec-required) from any
    # hardcoded absolute threshold somewhere in roughly (0, 0.4). The existing
    # pure_noise test above only exercises an importance of exactly 0.0 vs. a
    # dominant feature's ~1.0 (normalized) — any positive absolute threshold in
    # that whole range would coincidentally pass that test too. Here we need THREE
    # features: a dominant one, one genuinely below 1% of its importance (must be
    # dropped) but NOT at exactly 0.0, and one genuinely at/above ~2% (must be
    # kept) — so a buggy absolute threshold would get at least one of the two
    # verdicts wrong for whatever constant it hardcoded.
    #
    # Fixture design: strong_signal alone would perfectly determine the label
    # (score = strong_signal); weak_above_threshold is mixed in with a real,
    # substantial weight (0.5) so the model must also use it to fit the label
    # exactly, giving it genuine, large importance (~30-37% of max in practice).
    # weak_below_threshold carries NO signal at all (independent noise) but still
    # picks up a small amount of spurious importance from XGBoost's tree splits in
    # a finite sample — this residual noise-driven importance is what needs a
    # large sample (n=20,000) to reliably suppress below the 1% relative
    # threshold; smaller samples (verified up to n=10,000) let it drift above 1%
    # on unlucky seeds (e.g. seed 12 at n=10,000 gave weak_below ~1.08%).
    #
    # Verified by direct execution against the real prune_by_importance (not
    # assumed) across 60 different seeds at n=20,000: weak_below_threshold's
    # importance never exceeded 0.68% of max (well under the 1% threshold) and
    # weak_above_threshold's never fell below ~30% (well over it) — so this is not
    # a coin-flip fixture the way an earlier fixture in this plan's history was
    # (see git log for "fix: correct test_filter_by_correlation..."). seed=42 below
    # is representative, not cherry-picked for a rare pass.
    rng = np.random.default_rng(42)
    n = 20_000
    strong = rng.normal(size=n)
    weak_above = rng.normal(size=n)
    weak_below = rng.normal(size=n)  # pure noise, unrelated to the label

    score = strong + 0.5 * weak_above
    labels = pd.Series((score > 0).astype(float))
    features = pd.DataFrame({
        "strong_signal": strong,
        "weak_below_threshold": weak_below,
        "weak_above_threshold": weak_above,
    })

    kept, drop_log, model = prune_by_importance(
        features, ["strong_signal", "weak_below_threshold", "weak_above_threshold"], labels,
        train_split_fraction=0.8, model_params=MODEL_PARAMS, importance_threshold_pct=1.0,
    )

    assert set(kept) == {"strong_signal", "weak_above_threshold"}
    assert len(drop_log) == 1
    assert drop_log[0]["dropped"] == "weak_below_threshold"
    assert drop_log[0]["reason"] == "low_importance"
    # weak_below's importance must be nonzero (a real, if tiny, measured value) —
    # not the degenerate exactly-0.0 case the pure_noise test above already covers.
    assert drop_log[0]["importance"] > 0.0


def test_prune_by_importance_handles_nan_features_natively():
    # XGBoost handles NaN natively (learns an optimal default split direction) — this
    # must NOT crash or require the caller to impute missing feature values first.
    rng = np.random.default_rng(4)
    n = 400
    strong = rng.normal(size=n)
    labels = pd.Series((strong > 0).astype(float))
    features = pd.DataFrame({"strong_signal": strong})
    features.loc[::10, "strong_signal"] = np.nan  # 10% missing

    kept, drop_log, model = prune_by_importance(
        features, ["strong_signal"], labels,
        train_split_fraction=0.8, model_params=MODEL_PARAMS, importance_threshold_pct=1.0,
    )

    assert kept == ["strong_signal"]
