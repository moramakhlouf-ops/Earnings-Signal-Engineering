import numpy as np
import pandas as pd

from src.features.build_features import build_features


def _tiny_fixture():
    # One ticker, one event, small enough to trace by hand.
    dates = pd.bdate_range("2020-01-01", periods=40)
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 1, 40))
    prices = pd.DataFrame({
        "date": dates, "ticker": "AAA",
        "open": close + rng.normal(0, 0.2, 40), "high": close + 0.5, "low": close - 0.5,
        "close": close, "volume": rng.integers(1_000_000, 2_000_000, 40),
    })

    # 4 trailing quarters before the event (dates[30]) so surprise_mean_4q/std_4q
    # (surprise_lookback_quarters=4, see config below) resolve to real numbers rather
    # than NaN — a 2-row history would leave rolling(4, min_periods=4) permanently
    # NaN, which would make the "identical across horizons" test below compare
    # NaN == NaN (always False under IEEE 754) instead of actually verifying the
    # joiner's duplication of a real value.
    earnings_history = pd.DataFrame({
        "ticker": ["AAA"] * 5,
        "earnings_date": pd.to_datetime(
            ["2019-01-02", "2019-04-01", "2019-07-01", "2019-10-01", dates[30]]
        ),
        "eps_estimate": [1.0, 1.0, 1.0, 1.0, 1.1],
        "eps_actual": [1.02, 0.98, 1.03, 1.05, 1.2],
        "eps_surprise_pct": [2.0, -2.0, 3.0, 5.0, 9.1],
        "before_open": [False] * 5,
    })

    regime_tagged_events = pd.DataFrame({
        "ticker": ["AAA"], "earnings_date": [dates[30]],
        "eps_estimate": [1.1], "eps_actual": [1.2], "eps_surprise_pct": [9.1],
        "before_open": [False], "company_name": ["AAA Inc."], "gics_sector": ["Technology"],
        "regime_state_t3": [1.0], "regime_confidence_t3": [0.8], "favorable_regime_t3": [True],
        "regime_state_t0": [1.0], "regime_confidence_t0": [0.75], "favorable_regime_t0": [True],
    })

    macro_features = pd.DataFrame({
        "date": dates,
        "vix_level": np.linspace(14, 20, 40), "term_spread": np.linspace(0.3, 0.4, 40),
        "credit_spread": np.linspace(1.0, 1.2, 40), "inflation_yoy": np.linspace(2.0, 2.2, 40),
        "gdp_growth": np.linspace(1.5, 1.8, 40),
    })

    config = {
        "earnings": {"surprise_lookback_quarters": 4},
        "technical": {
            "return_windows_days": [5, 10, 20, 60], "sma_windows_days": [20, 50, 200],
            "atr_window_days": 14,
            "rsi_window_days": 14, "volume_avg_window_days": 20,
        },
    }
    return regime_tagged_events, macro_features, earnings_history, prices, config


def test_build_features_produces_one_wide_row_per_event_with_t3_t0_suffixes():
    regime_tagged_events, macro_features, earnings_history, prices, config = _tiny_fixture()

    result = build_features(
        regime_tagged_events, macro_features, earnings_history, prices, config,
        t_minus_offset_days=3,
    )

    assert len(result) == 1
    for col in ["vix_level_t3", "vix_level_t0", "regime_state_t3", "regime_state_t0",
                "surprise_mean_4q_t3", "surprise_mean_4q_t0",
                "rsi_14_t3", "rsi_14_t0", "announcement_gap_pct_t0"]:
        assert col in result.columns
    assert "announcement_gap_pct_t3" not in result.columns  # T-3 has no reaction features


def test_build_features_earnings_columns_are_identical_across_horizons():
    regime_tagged_events, macro_features, earnings_history, prices, config = _tiny_fixture()

    result = build_features(
        regime_tagged_events, macro_features, earnings_history, prices, config,
        t_minus_offset_days=3,
    )

    # the strictly-prior-quarter earnings features are horizon-independent by design
    # (Section 3 of the spec); surprise_direction is NOT one of them — see the test below
    assert result.loc[0, "surprise_mean_4q_t3"] == result.loc[0, "surprise_mean_4q_t0"]
    assert result.loc[0, "beat_streak_t3"] == result.loc[0, "beat_streak_t0"]


def test_build_features_t3_block_never_reveals_the_events_own_surprise_direction():
    # Regression test for a real target-leakage bug found in final review:
    # surprise_direction_t3 used to be sign(this event's own eps_surprise_pct) — not known
    # until after the announcement. This must not exist at all in the T-3 block; it's a
    # legitimate T+0-only feature (the realized outcome a post-announcement signal uses).
    regime_tagged_events, macro_features, earnings_history, prices, config = _tiny_fixture()

    result = build_features(
        regime_tagged_events, macro_features, earnings_history, prices, config,
        t_minus_offset_days=3,
    )

    assert "surprise_direction_t3" not in result.columns
    assert "surprise_direction_t0" in result.columns


def test_build_features_keeps_identity_columns_unduplicated():
    regime_tagged_events, macro_features, earnings_history, prices, config = _tiny_fixture()

    result = build_features(
        regime_tagged_events, macro_features, earnings_history, prices, config,
        t_minus_offset_days=3,
    )

    assert list(result.loc[0, ["ticker", "company_name", "gics_sector"]]) == ["AAA", "AAA Inc.", "Technology"]
    assert "ticker_t3" not in result.columns
