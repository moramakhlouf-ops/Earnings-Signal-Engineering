"""Entry point for Stage 2 (regime detection) of the earnings-signal pipeline.

Must be run under .venv312 (see README's "Regime detection environment" section) —
hmmlearn is not installed in the project's primary Python 3.14 environment.

Usage:
    .venv312/Scripts/python.exe scripts/run_regime.py --config config/regime.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.logging_utils import get_logger
from src.regime.calendar import build_trading_calendar
from src.regime.features import build_macro_feature_table
from src.regime.filtering import compute_filtered_probabilities
from src.regime.hmm_model import fit_hmm, standardize_features
from src.regime.labeling import identify_favorable_state
from src.regime.tag_events import tag_events

logger = get_logger("run_regime")


def main(config_path: str) -> None:
    config = load_config(config_path)
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    hmm_config = config["hmm"]

    logger.info("=== Stage 2: Regime detection starting ===")

    macro = pd.read_csv(raw_dir / "macro.csv", parse_dates=["date"])
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    events = pd.read_parquet(processed_dir / "events.parquet")

    features = build_macro_feature_table(macro)
    logger.info(
        "Built macro feature table: %d rows, %s to %s",
        len(features), features["date"].min(), features["date"].max(),
    )

    X, mean, std = standardize_features(features)
    model = fit_hmm(
        X, n_components=hmm_config["n_components"], covariance_type=hmm_config["covariance_type"],
        n_iter=hmm_config["n_iter"], random_state=hmm_config["random_state"],
    )
    logger.info("HMM converged in %d iterations", model.monitor_.iter)
    logger.info("Transition matrix:\n%s", model.transmat_)

    favorable_state = identify_favorable_state(model, favorable_feature=hmm_config["favorable_feature"])
    logger.info("Favorable state: %d (means: %s)", favorable_state, model.means_.tolist())

    filtered = compute_filtered_probabilities(model, X)
    trading_calendar = build_trading_calendar(prices)

    tagged_events = tag_events(
        events, features["date"], filtered, favorable_state,
        confidence_threshold=hmm_config["confidence_threshold"],
        trading_calendar=trading_calendar,
        t_minus_offset_days=hmm_config["t_minus_offset_days"],
    )

    out_path = processed_dir / "regime_tagged_events.parquet"
    tagged_events.to_parquet(out_path, index=False)

    n_events = len(tagged_events)
    n_untagged_t3 = tagged_events["regime_state_t3"].isna().sum()
    n_untagged_t0 = tagged_events["regime_state_t0"].isna().sum()
    n_favorable_t3 = tagged_events["favorable_regime_t3"].sum()
    n_favorable_t0 = tagged_events["favorable_regime_t0"].sum()
    logger.info(
        "Saved %d regime-tagged events to %s (untagged: T-3=%d T+0=%d; "
        "confidently favorable: T-3=%d T+0=%d)",
        n_events, out_path, n_untagged_t3, n_untagged_t0, n_favorable_t3, n_favorable_t0,
    )

    logger.info("=== Stage 2: Regime detection complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 2 (regime detection) of the pipeline.")
    parser.add_argument("--config", default="config/regime.yaml")
    args = parser.parse_args()
    main(args.config)
