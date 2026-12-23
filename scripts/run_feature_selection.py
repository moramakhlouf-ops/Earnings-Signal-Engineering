"""Entry point for Stage 4 (feature selection) of the earnings-signal pipeline.

Runs under the PRIMARY Python environment — no hmmlearn/.venv312 needed.

Usage:
    python scripts/run_feature_selection.py --config config/models.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.features.selection import filter_by_correlation, prune_by_importance
from src.logging_utils import get_logger
from src.models.targets import compute_forward_return_labels, resolve_entry_dates
from src.regime.calendar import build_trading_calendar

logger = get_logger("run_feature_selection")

_HORIZONS = {
    "t3": "t3_entry_date",
    "t0": "t0_entry_date",
}


def _chronological_sort_order(events_with_dates: pd.DataFrame, entry_date_col: str) -> pd.Index:
    """Return the index that sorts `events_with_dates` ascending by `entry_date_col`.

    Split out from `_select_for_horizon` so the chronological-sort behavior (spec
    Section 2: "a simple chronological 80/20 train/holdout split ... sorted by
    earnings_date") can be unit-tested in isolation, independent of the rest of the
    selection pipeline.
    """
    return events_with_dates[entry_date_col].sort_values(
        kind="stable", na_position="last"
    ).index


def _select_for_horizon(
    horizon: str, features: pd.DataFrame, events_with_dates: pd.DataFrame,
    prices: pd.DataFrame, trading_calendar, config: dict,
) -> tuple[list[str], pd.Series, list[dict]]:
    entry_date_col = _HORIZONS[horizon]
    holding_period_days = config["target"]["holding_period_days"]

    # features.parquet and regime_tagged_events.parquet (hence events_with_dates,
    # derived from it) are expected to be row-for-row aligned by (ticker,
    # earnings_date) — verified against real data before writing the sort below —
    # but nothing upstream enforces this. Guard it explicitly before sorting: sorting
    # both frames by the SAME positional order only keeps each row's label matched to
    # its own feature row if they started out aligned. A future data change that broke
    # this alignment would otherwise silently pair a feature row with the wrong
    # event's label.
    if len(features) != len(events_with_dates) or not (
        (features["ticker"].values == events_with_dates["ticker"].values).all()
        and (features["earnings_date"].values == events_with_dates["earnings_date"].values).all()
    ):
        raise ValueError(
            "features and events_with_dates are not row-aligned by (ticker, earnings_date) — "
            "cannot safely sort them together"
        )

    # Sort chronologically by this horizon's entry date so prune_by_importance's
    # positional train/holdout split is genuinely time-ordered — spec Section 2:
    # "a simple chronological 80/20 train/holdout split ... sorted by earnings_date".
    # Without this, the native row order (ticker, earnings_date) from ingestion
    # (src/ingestion/build_events.py) is ticker-clustered, not time-ordered, so the
    # "first 80%" used to fit the baseline model would be the first ~80% of tickers
    # alphabetically, not the earliest 80% of events in time.
    sort_order = _chronological_sort_order(events_with_dates, entry_date_col)
    events_sorted = events_with_dates.loc[sort_order].reset_index(drop=True)
    features_sorted = features.loc[sort_order].reset_index(drop=True)

    labels_df = compute_forward_return_labels(
        events_sorted["ticker"], events_sorted[entry_date_col],
        prices, trading_calendar, holding_period_days,
    )
    labels = labels_df["label"]

    feature_columns = [c for c in features_sorted.columns if c.endswith(f"_{horizon}")]
    numeric_columns = [c for c in feature_columns if features_sorted[c].dtype != bool]
    boolean_columns = [c for c in feature_columns if features_sorted[c].dtype == bool]
    sel_config = config["feature_selection"]

    # Boolean features (e.g. favorable_regime_{t3,t0}) skip correlation filtering
    # (Pearson correlation isn't meaningful pre-filter for a boolean flag against
    # continuous features) but still go through importance pruning — spec Section 2.
    kept_corr, corr_log = filter_by_correlation(
        features_sorted, numeric_columns, labels, sel_config["correlation_threshold"]
    )
    importance_candidates = kept_corr + boolean_columns
    kept_final, importance_log, _model = prune_by_importance(
        features_sorted, importance_candidates, labels,
        sel_config["train_split_fraction"], sel_config["baseline_model"],
        sel_config["importance_threshold_pct"],
    )

    logger.info(
        "%s: %d raw features -> %d after correlation filter -> %d after importance pruning",
        horizon, len(feature_columns), len(importance_candidates), len(kept_final),
    )
    return kept_final, labels, corr_log + importance_log


def main(config_path: str) -> None:
    config = load_config(config_path)
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Stage 4: Feature selection starting ===")

    features = pd.read_parquet(processed_dir / "features.parquet")
    regime_tagged_events = pd.read_parquet(processed_dir / "regime_tagged_events.parquet")
    prices = pd.read_parquet(raw_dir / "prices.parquet")

    trading_calendar = build_trading_calendar(prices)
    # Stage 2's config is the single source of truth for the T-3 offset — Stage 3's
    # own entry point (scripts/run_features.py) sources it the same way, so this
    # script's re-derived entry dates stay guaranteed in sync with Stage 3's, rather
    # than silently drifting if config/regime.yaml's offset is ever changed.
    regime_config = load_config("config/regime.yaml")
    t_minus_offset_days = regime_config["hmm"]["t_minus_offset_days"]
    events_with_dates = resolve_entry_dates(
        regime_tagged_events, trading_calendar, t_minus_offset_days=t_minus_offset_days
    )

    selected = {}
    for horizon in _HORIZONS:
        kept, labels, drop_log = _select_for_horizon(
            horizon, features, events_with_dates, prices, trading_calendar, config
        )
        selected[horizon] = kept

        # Explicit columns (union of filter_by_correlation's and prune_by_importance's
        # drop_log entry shapes) so an empty drop_log still writes a readable header
        # row instead of an empty file that pd.read_csv() can't parse.
        drop_df = pd.DataFrame(
            drop_log,
            columns=["dropped", "reason", "redundant_with", "correlation", "importance", "threshold"],
        )
        drop_path = reports_dir / f"{horizon}_dropped_features.csv"
        drop_df.to_csv(drop_path, index=False)
        logger.info(
            "%s: label coverage %d/%d (%.1f%% positive), %d features dropped -> %s",
            horizon, labels.notna().sum(), len(labels),
            100 * labels.dropna().mean() if labels.notna().any() else float("nan"),
            len(drop_log), drop_path,
        )

    out_path = processed_dir / "selected_features.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)
    logger.info("Saved selected feature lists to %s: t3=%d features, t0=%d features",
                out_path, len(selected["t3"]), len(selected["t0"]))

    logger.info("=== Stage 4: Feature selection complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 4 (feature selection) of the pipeline.")
    parser.add_argument("--config", default="config/models.yaml")
    args = parser.parse_args()
    main(args.config)
