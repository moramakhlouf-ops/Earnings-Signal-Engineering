"""Entry point for Stage 3 (feature engineering) of the earnings-signal pipeline.

Runs under the PRIMARY Python environment — no hmmlearn/.venv312 needed.

Usage:
    python scripts/run_features.py --config config/features.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.features.build_features import build_features
from src.logging_utils import get_logger
# Safe to import at module level: build_macro_feature_table is pure pandas and carries no
# hmmlearn dependency, so it does not pull Stage 2's .venv312-only requirements into Stage 3.
from src.regime.features import build_macro_feature_table

logger = get_logger("run_features")


def main(config_path: str) -> None:
    config = load_config(config_path)
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])

    # Stage 2's config is the single source of truth for the T-3 offset; Stage 3 must use the
    # same value or its T-3 features would silently disagree with Stage 2's regime tagging.
    regime_config = load_config("config/regime.yaml")
    t_minus_offset_days = regime_config["hmm"]["t_minus_offset_days"]

    logger.info("=== Stage 3: Feature engineering starting ===")

    regime_tagged_events = pd.read_parquet(processed_dir / "regime_tagged_events.parquet")
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    earnings_history = pd.read_parquet(raw_dir / "earnings.parquet")
    macro_raw = pd.read_csv(raw_dir / "macro.csv", parse_dates=["date"])

    macro_features = build_macro_feature_table(macro_raw)

    features = build_features(
        regime_tagged_events, macro_features, earnings_history, prices, config,
        t_minus_offset_days=t_minus_offset_days,
    )

    out_path = processed_dir / "features.parquet"
    features.to_parquet(out_path, index=False)

    nan_counts = features.isna().sum()
    nonzero_nan = nan_counts[nan_counts > 0]
    logger.info(
        "Saved %d feature rows (%d columns) to %s. Columns with any NaN:\n%s",
        len(features), len(features.columns), out_path, nonzero_nan.to_string(),
    )

    logger.info("=== Stage 3: Feature engineering complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 3 (feature engineering) of the pipeline.")
    parser.add_argument("--config", default="config/features.yaml")
    args = parser.parse_args()
    main(args.config)
