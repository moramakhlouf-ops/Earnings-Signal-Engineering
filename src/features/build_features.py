"""Joiner: assembles the wide, per-event feature table from all three domains."""
from __future__ import annotations

import pandas as pd

from src.features.earnings import (
    EARNINGS_FEATURE_COLUMNS,
    EARNINGS_PRIOR_ONLY_COLUMNS,
    build_earnings_features,
)
from src.features.macro import lookup_raw_macro_values
from src.features.technical import (
    REACTION_FEATURE_COLUMNS,
    SETUP_FEATURE_COLUMNS,
    build_reaction_features,
    compute_technical_indicators,
    lookup_setup_features,
)
from src.regime.calendar import build_trading_calendar, shift_trading_days
from src.regime.features import FEATURE_COLUMNS as MACRO_FEATURE_COLUMNS

_IDENTITY_COLUMNS = [
    "ticker", "earnings_date", "company_name", "gics_sector",
    "regime_state_t3", "regime_confidence_t3", "favorable_regime_t3",
    "regime_state_t0", "regime_confidence_t0", "favorable_regime_t0",
]


def build_features(
    regime_tagged_events: pd.DataFrame,
    macro_features: pd.DataFrame,
    earnings_history: pd.DataFrame,
    prices: pd.DataFrame,
    config: dict,
    t_minus_offset_days: int,
) -> pd.DataFrame:
    """Build the wide, per-event feature table (one row per event, _t3/_t0 suffixed columns).

    `t_minus_offset_days` must match Stage 2's config/regime.yaml `hmm.t_minus_offset_days`
    (the caller is responsible for sourcing it from there — see scripts/run_features.py).
    """
    events = regime_tagged_events.copy()
    trading_calendar = build_trading_calendar(prices)

    t3_dates, t0_reaction_dates, t0_setup_dates = [], [], []
    for _, row in events.iterrows():
        t3_dates.append(shift_trading_days(row["earnings_date"], -t_minus_offset_days, trading_calendar))
        if row["before_open"]:
            reaction = shift_trading_days(row["earnings_date"], 0, trading_calendar)
        else:
            reaction = shift_trading_days(row["earnings_date"], 1, trading_calendar)
        t0_reaction_dates.append(reaction)
        t0_setup_dates.append(shift_trading_days(reaction, -1, trading_calendar) if reaction is not None else None)

    events["__t3_date__"] = t3_dates
    events["__t0_reaction_date__"] = t0_reaction_dates
    events["__t0_setup_date__"] = t0_setup_dates

    # --- Macro domain ---
    macro_t3 = lookup_raw_macro_values(events["__t3_date__"], macro_features)
    macro_t0 = lookup_raw_macro_values(events["__t0_setup_date__"], macro_features)
    macro_t3.columns = [f"{c}_t3" for c in MACRO_FEATURE_COLUMNS]
    macro_t0.columns = [f"{c}_t0" for c in MACRO_FEATURE_COLUMNS]

    # --- Earnings-context domain ---
    # surprise_direction is the CURRENT event's own outcome — not known until after the
    # announcement, so it must NOT appear in the T-3 (pre-announcement) block. The other
    # four are genuinely computed from strictly prior quarters and are horizon-independent.
    earnings_features = build_earnings_features(
        earnings_history, config["earnings"]["surprise_lookback_quarters"]
    )
    events_with_earnings = events.merge(
        earnings_features[["ticker", "earnings_date"] + EARNINGS_FEATURE_COLUMNS],
        on=["ticker", "earnings_date"], how="left",
    )
    if len(events_with_earnings) != len(events):
        raise ValueError(
            f"Merging earnings_history onto events changed row count from {len(events)} "
            f"to {len(events_with_earnings)} — earnings_history likely has duplicate "
            "(ticker, earnings_date) keys"
        )
    earnings_t3 = events_with_earnings[EARNINGS_PRIOR_ONLY_COLUMNS].copy()
    earnings_t3.columns = [f"{c}_t3" for c in EARNINGS_PRIOR_ONLY_COLUMNS]
    earnings_t0 = events_with_earnings[EARNINGS_FEATURE_COLUMNS].copy()
    earnings_t0.columns = [f"{c}_t0" for c in EARNINGS_FEATURE_COLUMNS]

    # --- Technical domain ---
    indicators = compute_technical_indicators(prices, config["technical"])
    setup_t3 = lookup_setup_features(events["ticker"], events["__t3_date__"], indicators)
    setup_t0 = lookup_setup_features(events["ticker"], events["__t0_setup_date__"], indicators)
    setup_t3.columns = [f"{c}_t3" for c in SETUP_FEATURE_COLUMNS]
    setup_t0.columns = [f"{c}_t0" for c in SETUP_FEATURE_COLUMNS]

    reaction_t0 = build_reaction_features(
        events["ticker"], events["__t0_reaction_date__"], events["__t0_setup_date__"], prices, indicators
    )
    reaction_t0.columns = [f"{c}_t0" for c in REACTION_FEATURE_COLUMNS]

    result = pd.concat(
        [
            events[_IDENTITY_COLUMNS].reset_index(drop=True),
            macro_t3.reset_index(drop=True), macro_t0.reset_index(drop=True),
            earnings_t3.reset_index(drop=True), earnings_t0.reset_index(drop=True),
            setup_t3.reset_index(drop=True), setup_t0.reset_index(drop=True),
            reaction_t0.reset_index(drop=True),
        ],
        axis=1,
    )
    return result
