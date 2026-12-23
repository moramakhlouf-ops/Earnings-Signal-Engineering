"""Tag each event's T-3 and T+0 dates with regime state, confidence, and favorability."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.calendar import shift_trading_days


def _lookup(date, date_to_row, filtered_probs, favorable_state):
    if date is None:
        return None, None
    row = date_to_row.get(date)
    if row is None:
        return None, None
    probs = filtered_probs[row]
    state = int(probs.argmax())
    confidence = float(probs.max())
    return state, confidence


def tag_events(
    events: pd.DataFrame,
    feature_dates: pd.Series,
    filtered_probs: np.ndarray,
    favorable_state: int,
    confidence_threshold: float,
    trading_calendar: pd.DatetimeIndex,
    t_minus_offset_days: int,
) -> pd.DataFrame:
    """Add regime_state_t3/t0, regime_confidence_t3/t0, favorable_regime_t3/t0 columns.

    T-3 date = `t_minus_offset_days` trading days before earnings_date. T+0 date =
    earnings_date itself if before_open, otherwise the next trading day. Dates outside
    the HMM's usable feature range (macro burn-in, or beyond the last fitted date) get
    NaN state/confidence and favorable_regime=False — flagged, never fabricated.
    """
    date_to_row = {d: i for i, d in enumerate(feature_dates)}
    result = events.copy()

    for horizon_name, date_fn in [
        ("t3", lambda row: shift_trading_days(row["earnings_date"], -t_minus_offset_days, trading_calendar)),
        # Both branches route through shift_trading_days so a non-trading earnings_date
        # snaps forward to the next session in either case; a before_open date that is
        # already a trading day is returned unchanged by the offset-0 call.
        ("t0", lambda row: shift_trading_days(row["earnings_date"], 0, trading_calendar)
            if row["before_open"]
            else shift_trading_days(row["earnings_date"], 1, trading_calendar)),
    ]:
        states, confidences, favorable = [], [], []
        for _, row in events.iterrows():
            date = date_fn(row)
            state, confidence = _lookup(date, date_to_row, filtered_probs, favorable_state)
            states.append(state)
            confidences.append(confidence)
            favorable.append(bool(state == favorable_state and confidence is not None
                                   and confidence >= confidence_threshold))
        result[f"regime_state_{horizon_name}"] = states
        result[f"regime_confidence_{horizon_name}"] = confidences
        result[f"favorable_regime_{horizon_name}"] = favorable

    return result
