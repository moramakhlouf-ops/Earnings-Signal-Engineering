"""Convert Stage 3's normalized ATR feature back to price units, and derive the
stop/target price levels a trade's ATR-based risk management uses. See design spec
Section 2.
"""
from __future__ import annotations


def compute_atr_dollars(atr_pct: float, entry_price: float) -> float:
    """Invert Stage 3's atr_pct = ATR14/close*100 definition back to price units."""
    return atr_pct * entry_price / 100


def compute_stop_target(
    entry_price: float, atr_dollars: float, direction: str,
    stop_multiplier: float, target_multiplier: float,
) -> tuple[float, float]:
    """Return (stop_price, target_price) for a trade in `direction` ("long" or "short").

    Long: stop below entry, target above. Short: mirrored -- stop above entry, target
    below, since falling price is the winning direction for a short.
    """
    if direction == "long":
        stop = entry_price - stop_multiplier * atr_dollars
        target = entry_price + target_multiplier * atr_dollars
    else:
        stop = entry_price + stop_multiplier * atr_dollars
        target = entry_price - target_multiplier * atr_dollars
    return stop, target
