"""Entry point for Stage 5 (model training) of the earnings-signal pipeline.

Runs under the PRIMARY Python environment — no hmmlearn/.venv312 needed.

Usage:
    python scripts/run_model_training.py --config config/model_search_space.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.logging_utils import get_logger
from src.models.folds import compute_exit_dates, generate_annual_folds
from src.models.search import expand_grid
from src.models.targets import compute_forward_return_labels, resolve_entry_dates
from src.models.train import run_walk_forward
from src.regime.calendar import build_trading_calendar

logger = get_logger("run_model_training")

_HORIZONS = {
    "t3": "t3_entry_date",
    "t0": "t0_entry_date",
}



def _build_horizon_table(
    horizon: str, features: pd.DataFrame, events_with_dates: pd.DataFrame,
    prices: pd.DataFrame, trading_calendar: pd.DatetimeIndex,
    holding_period_days: int, feature_columns: list[str],
) -> pd.DataFrame:
    entry_date_col = _HORIZONS[horizon]

    # Same row-alignment guard as Stage 4 (scripts/run_feature_selection.py) — features
    # and events_with_dates must be row-for-row aligned by (ticker, earnings_date), and
    # nothing upstream enforces this structurally.
    if len(features) != len(events_with_dates) or not (
        (features["ticker"].values == events_with_dates["ticker"].values).all()
        and (features["earnings_date"].values == events_with_dates["earnings_date"].values).all()
    ):
        raise ValueError(
            "features and events_with_dates are not row-aligned by (ticker, earnings_date) — "
            "cannot safely combine them"
        )

    entry_dates = events_with_dates[entry_date_col].reset_index(drop=True)
    labels_df = compute_forward_return_labels(
        events_with_dates["ticker"], entry_dates, prices, trading_calendar, holding_period_days,
    )
    exit_dates = compute_exit_dates(entry_dates, trading_calendar, holding_period_days)

    table = pd.concat([
        events_with_dates[["ticker", "earnings_date"]].reset_index(drop=True),
        features[feature_columns].reset_index(drop=True),
    ], axis=1)
    table["entry_date"] = entry_dates
    table["exit_date"] = exit_dates
    table["label"] = labels_df["label"].reset_index(drop=True)
    table["forward_return_pct"] = labels_df["forward_return_pct"].reset_index(drop=True)
    return table


def main(config_path: str) -> None:
    config = load_config(config_path)
    models_config = load_config("config/models.yaml")
    regime_config = load_config("config/regime.yaml")

    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Stage 5: Model training starting ===")

    features = pd.read_parquet(processed_dir / "features.parquet")
    regime_tagged_events = pd.read_parquet(processed_dir / "regime_tagged_events.parquet")
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    with open(processed_dir / "selected_features.json", encoding="utf-8") as f:
        selected_features = json.load(f)

    trading_calendar = build_trading_calendar(prices)
    t_minus_offset_days = regime_config["hmm"]["t_minus_offset_days"]
    events_with_dates = resolve_entry_dates(
        regime_tagged_events, trading_calendar, t_minus_offset_days=t_minus_offset_days
    )

    holding_period_days = models_config["target"]["holding_period_days"]
    fold_scheme = config["fold_scheme"]
    folds = generate_annual_folds(fold_scheme["first_test_year"], fold_scheme["last_test_year"])
    grid = expand_grid(config["xgboost_grid"])
    random_state = config["random_state"]

    for horizon in _HORIZONS:
        feature_columns = selected_features[horizon]
        table = _build_horizon_table(
            horizon, features, events_with_dates, prices, trading_calendar,
            holding_period_days, feature_columns,
        )

        predictions, fold_hyperparams = run_walk_forward(
            table, feature_columns, "label", "entry_date", "exit_date",
            folds, grid, fold_scheme["inner_train_fraction"], random_state,
        )
        pred_path = processed_dir / f"predictions_{horizon}.parquet"
        predictions.to_parquet(pred_path, index=False)
        hp_path = reports_dir / f"{horizon}_fold_hyperparams.csv"
        fold_hyperparams.to_csv(hp_path, index=False)
        logger.info(
            "%s: walk-forward complete, %d OOS predictions across %d folds -> %s (hyperparams: %s)",
            horizon, len(predictions), len(folds), pred_path, hp_path,
        )

    logger.info("=== Stage 5: Model training complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 5 (model training) of the pipeline.")
    parser.add_argument("--config", default="config/model_search_space.yaml")
    args = parser.parse_args()
    main(args.config)
