"""Apply the fixed round-trip transaction cost assumption to a trade's gross return.
See design spec: 5bps/side, sourced from S&P 500 direct-indexing transaction-cost
research matching this project's actual trading style (individual constituent stocks).
"""
from __future__ import annotations


def apply_transaction_costs(gross_return_pct: float, cost_bps_per_side: float) -> float:
    """Subtract entry + exit costs (2x cost_bps_per_side total) from a trade's gross return."""
    return gross_return_pct - (2 * cost_bps_per_side / 10000)
