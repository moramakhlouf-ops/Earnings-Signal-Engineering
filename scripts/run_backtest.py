"""Entry point for Stage 6 (backtest) of the earnings-signal pipeline.

Runs under the PRIMARY Python environment -- no hmmlearn/.venv312 needed.

Usage:
    python scripts/run_backtest.py --config config/backtest.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.logging_utils import get_logger
from src.backtest.trade_construction import construct_trades
from src.models.folds import compute_exit_dates
from src.regime.calendar import build_trading_calendar

logger = get_logger("run_backtest")

_HORIZONS = ("t3", "t0")
_SOURCES = {"": "primary walk-forward"}


def _build_events_table(
    horizon: str, source_suffix: str, features: pd.DataFrame, processed_dir: Path,
) -> pd.DataFrame:
    predictions = pd.read_parquet(processed_dir / f"predictions_{horizon}{source_suffix}.parquet")

    feature_cols = features[[
        "ticker", "earnings_date", f"atr_pct_{horizon}",
        f"regime_state_{horizon}", f"favorable_regime_{horizon}",
    ]].rename(columns={
        f"atr_pct_{horizon}": "atr_pct",
        f"regime_state_{horizon}": "regime_state",
        f"favorable_regime_{horizon}": "favorable_regime",
    })

    events = predictions.merge(feature_cols, on=["ticker", "earnings_date"], how="left")

    exit_date_col = "test_year" if "test_year" in events.columns else "test_block"
    logger.info(
        "%s%s: %d predictions loaded (spanning %s)",
        horizon, source_suffix, len(events), sorted(events[exit_date_col].unique()),
    )
    return events


def main(config_path: str) -> None:
    config = load_config(config_path)
    models_config = load_config("config/models.yaml")
    regime_config = load_config("config/regime.yaml")

    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])

    logger.info("=== Stage 6: Backtest starting ===")

    features = pd.read_parquet(processed_dir / "features.parquet")
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    trading_calendar = build_trading_calendar(prices)

    holding_period_days = models_config["target"]["holding_period_days"]

    atr_config, cost_config, sizing_config = config["atr"], config["costs"], config["sizing"]

    for horizon in _HORIZONS:
        for source_suffix in _SOURCES:
            events = _build_events_table(horizon, source_suffix, features, processed_dir)
            events["exit_date"] = compute_exit_dates(
                events["entry_date"], trading_calendar, holding_period_days,
            )

            trades = construct_trades(
                events, prices, trading_calendar,
                stop_multiplier=atr_config["stop_multiplier"],
                target_multiplier=atr_config["target_multiplier"],
                cost_bps_per_side=cost_config["cost_bps_per_side"],
                position_size_cap_pct=sizing_config["position_size_cap_pct"],
            )

            out_path = processed_dir / f"trades_{horizon}{source_suffix}.parquet"
            trades.to_parquet(out_path, index=False)

            n_skipped = len(events) - len(trades)
            n_long = (trades["direction"] == "long").sum() if len(trades) else 0
            n_short = (trades["direction"] == "short").sum() if len(trades) else 0
            mean_net = trades["net_return_pct"].mean() if len(trades) else float("nan")
            logger.info(
                "%s%s (%s): %d trades (%d long, %d short; %d skipped) -> %s "
                "(mean net_return_pct: %.4f)",
                horizon, source_suffix, _SOURCES[source_suffix],
                len(trades), n_long, n_short, n_skipped, out_path, mean_net,
            )

    logger.info("=== Stage 6: Backtest complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 6 (backtest) of the pipeline.")
    parser.add_argument("--config", default="config/backtest.yaml")
    args = parser.parse_args()
    main(args.config)
