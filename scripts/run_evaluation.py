"""Entry point for Stage 7 (evaluation) of the earnings-signal pipeline.

Runs under the PRIMARY Python environment -- no hmmlearn/.venv312 needed.

Usage:
    python scripts/run_evaluation.py --config config/evaluation.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.evaluation.buy_and_hold import build_buy_and_hold_returns
from src.evaluation.classification_metrics import compute_classification_metrics, delong_test_vs_chance
from src.evaluation.pead_baseline import construct_pead_trades
from src.evaluation.portfolio import build_daily_portfolio_returns, compute_economic_metrics
from src.evaluation.shap_importance import compute_shap_domain_importance, retrain_fold_models
from src.evaluation.stationarity import run_stationarity_tests
from src.logging_utils import get_logger
from src.models.folds import compute_exit_dates, generate_annual_folds
from src.models.search import expand_grid
from src.models.targets import compute_forward_return_labels, resolve_entry_dates
from src.regime.calendar import build_trading_calendar
from src.regime.features import build_macro_feature_table

logger = get_logger("run_evaluation")

_HORIZONS = ("t3", "t0")


def _classification_report(preds: pd.DataFrame, fold_col: str) -> dict:
    per_fold = {}
    for fold_value, group in preds.groupby(fold_col):
        metrics = compute_classification_metrics(group["label"], group["predicted_proba"], group["predicted_label"])
        z, p = delong_test_vs_chance(group["label"], group["predicted_proba"])
        metrics["delong_z"], metrics["delong_pvalue"] = z, p
        per_fold[str(fold_value)] = metrics

    aggregated = compute_classification_metrics(preds["label"], preds["predicted_proba"], preds["predicted_label"])
    z, p = delong_test_vs_chance(preds["label"], preds["predicted_proba"])
    aggregated["delong_z"], aggregated["delong_pvalue"] = z, p

    aucs = [m["auc"] for m in per_fold.values()]
    f1s = [m["f1"] for m in per_fold.values()]
    consistency = {
        "auc_std_across_folds": pd.Series(aucs).std(),
        "f1_std_across_folds": pd.Series(f1s).std(),
    }

    return {"per_fold": per_fold, "aggregated": aggregated, "consistency": consistency}


def _returns_only_metrics(returns: pd.Series) -> dict:
    """Sharpe/max-drawdown for a return series with no discrete trade set of its own
    (blend, buy-and-hold) -- hit_rate/mean_net_return_pct are not meaningful for these
    and come back NaN (compute_economic_metrics handles an empty trades frame cleanly).
    """
    return compute_economic_metrics(returns, pd.DataFrame({"net_return_pct": pd.Series([], dtype=float)}))


def main(config_path: str) -> None:
    config = load_config(config_path)
    model_config = load_config("config/model_search_space.yaml")
    models_config = load_config("config/models.yaml")
    regime_config = load_config("config/regime.yaml")

    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Stage 7: Evaluation starting ===")

    features = pd.read_parquet(processed_dir / "features.parquet")
    regime_tagged_events = pd.read_parquet(processed_dir / "regime_tagged_events.parquet")
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    with open(processed_dir / "selected_features.json", encoding="utf-8") as f:
        selected_features = json.load(f)

    trading_calendar = build_trading_calendar(prices)
    holding_period_days = models_config["target"]["holding_period_days"]
    t_minus_offset_days = regime_config["hmm"]["t_minus_offset_days"]
    events_with_dates = resolve_entry_dates(regime_tagged_events, trading_calendar, t_minus_offset_days)

    # --- Stationarity diagnostic (once, not per-horizon) ---
    # Final review caught a real bug: the event-level features table (`features`) has
    # one row per event, sorted by ticker then date, with the SAME macro value repeated
    # across every ticker on a given date -- running ADF/KPSS on that produces a
    # ticker-interleaved sawtooth, not a time series, and yields a false "stationary"
    # conclusion (empirically verified: term_spread and inflation_yoy are NOT clearly
    # stationary on the real chronological series, unlike what the interleaved version
    # reported). Use Stage 2's own macro feature table builder instead -- one row per
    # calendar date, correctly time-ordered.
    macro_raw = pd.read_csv(raw_dir / "macro.csv", parse_dates=["date"])
    macro_time_series = build_macro_feature_table(macro_raw).sort_values("date")
    stationarity_result = run_stationarity_tests(macro_time_series, config["stationarity_series"])
    stationarity_result.to_csv(reports_dir / "stationarity.csv", index=False)
    logger.info("Stationarity diagnostic written -> %s", reports_dir / "stationarity.csv")

    all_daily_returns = {}
    economic_rows = []
    classification_summary_rows = []

    for horizon in _HORIZONS:
        feature_columns = selected_features[horizon]

        # --- Classification metrics (walk-forward test predictions) ---
        for suffix in ("",):
            preds = pd.read_parquet(processed_dir / f"predictions_{horizon}{suffix}.parquet")
            fold_col = "test_year" if "test_year" in preds.columns else "test_block"
            report = _classification_report(preds, fold_col)
            out_path = reports_dir / f"classification_{horizon}{suffix}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str)
            logger.info("%s%s classification metrics -> %s", horizon, suffix, out_path)
            classification_summary_rows.append({
                "horizon": horizon, "source": "walk_forward",
                "auc": report["aggregated"]["auc"], "f1": report["aggregated"]["f1"],
                "delong_z": report["aggregated"]["delong_z"],
                "delong_pvalue": report["aggregated"]["delong_pvalue"],
                "auc_std_across_folds": report["consistency"]["auc_std_across_folds"],
                "f1_std_across_folds": report["consistency"]["f1_std_across_folds"],
            })

        # --- Trades and portfolio ---
        trades = pd.read_parquet(processed_dir / f"trades_{horizon}.parquet")
        daily_returns = build_daily_portfolio_returns(trades, prices, trading_calendar)
        all_daily_returns[horizon] = daily_returns

        for label, subset in [("blind", trades), ("narrowed", trades[trades["favorable_regime"] == True])]:
            subset_returns = build_daily_portfolio_returns(subset, prices, trading_calendar)
            metrics = compute_economic_metrics(subset_returns, subset)
            economic_rows.append({"series": f"{horizon}_{label}", **metrics})
            logger.info("%s (%s): sharpe=%.3f max_dd=%.3f hit_rate=%.3f", horizon, label,
                        metrics["sharpe_ratio"], metrics["max_drawdown"], metrics["hit_rate"])

        # --- SHAP ---
        folds = generate_annual_folds(model_config["fold_scheme"]["first_test_year"], model_config["fold_scheme"]["last_test_year"])
        grid = expand_grid(model_config["xgboost_grid"])
        # regime_tagged_events (the source of events_with_dates) already carries
        # regime_state/regime_confidence/favorable_regime_{t3,t0} columns from Stage 2,
        # which collide with the same names in `feature_columns` -- select only the
        # entry-date columns from events_with_dates so the merge doesn't silently
        # suffix the colliding names to _x/_y (pandas' default, no error raised).
        entry_dates_only = events_with_dates[["ticker", "earnings_date", "t3_entry_date", "t0_entry_date"]]
        table = entry_dates_only.merge(features[["ticker", "earnings_date"] + feature_columns], on=["ticker", "earnings_date"])
        entry_col = f"{horizon}_entry_date"
        table = table.rename(columns={entry_col: "entry_date"})
        table["exit_date"] = compute_exit_dates(table["entry_date"], trading_calendar, holding_period_days)
        # Compute the label directly (same as Stage 4/5), not derived from `trades`:
        # trades_{horizon}.parquet only covers the walk-forward TEST years (2018-2025),
        # since Stage 6 only backtested Stage 5's predictions. But retrain_fold_models
        # needs labels for the TRAINING window too (pre-2018 events) -- a `trades`-based
        # join left those rows all-NaN, emptying the first fold's training set entirely
        # (caught via a real ValueError on the actual full-universe run, not a review
        # comment). compute_forward_return_labels covers the full table instead.
        labels_df = compute_forward_return_labels(
            table["ticker"], table["entry_date"], prices, trading_calendar, holding_period_days,
        )
        table["label"] = labels_df["label"].reset_index(drop=True)

        models = retrain_fold_models(
            table, feature_columns, "label", "entry_date", "exit_date", folds, grid,
            model_config["fold_scheme"]["inner_train_fraction"], model_config["random_state"],
        )
        shap_result = compute_shap_domain_importance(
            models, table, feature_columns, folds, "entry_date", "label", config["feature_domains"],
        )
        shap_path = reports_dir / f"shap_{horizon}.csv"
        shap_result.to_csv(shap_path, index=False)
        logger.info("%s SHAP domain importance -> %s", horizon, shap_path)

    classification_summary_path = reports_dir / "classification_summary.csv"
    pd.DataFrame(classification_summary_rows).to_csv(classification_summary_path, index=False)
    logger.info("Classification summary -> %s", classification_summary_path)

    # --- Blend (T-3 + T+0), intersection of dates where both exist ---
    blend_returns = pd.concat(all_daily_returns.values(), axis=1).dropna().mean(axis=1)
    logger.info("Blend: %d overlapping trading days", len(blend_returns))
    blend_metrics = _returns_only_metrics(blend_returns)
    economic_rows.append({"series": "blend", **blend_metrics})

    # --- PEAD-only baseline (T+0 only) ---
    backtest_config = load_config("config/backtest.yaml")
    t0_events = events_with_dates.merge(
        features[["ticker", "earnings_date", "atr_pct_t0", "surprise_direction_t0"]],
        on=["ticker", "earnings_date"],
    )
    t0_events = t0_events.rename(columns={
        "t0_entry_date": "entry_date", "atr_pct_t0": "atr_pct",
        "surprise_direction_t0": "surprise_direction",
    })
    # Final review caught a real bug: without this filter, PEAD-only covered the full
    # 2015-2025 event universe while the ML strategy only ever trades the walk-forward
    # test years -- a mismatched comparison window that undermines H2's head-to-head
    # claim (the spec explicitly requires the "same 2018-2025 out-of-sample window").
    first_test_year = model_config["fold_scheme"]["first_test_year"]
    last_test_year = model_config["fold_scheme"]["last_test_year"]
    window_start = pd.Timestamp(f"{first_test_year}-01-01")
    window_end = pd.Timestamp(f"{last_test_year + 1}-01-01")
    t0_events = t0_events[
        (t0_events["entry_date"] >= window_start) & (t0_events["entry_date"] < window_end)
    ]
    t0_events["exit_date"] = compute_exit_dates(t0_events["entry_date"], trading_calendar, holding_period_days)
    pead_trades = construct_pead_trades(
        t0_events, prices, trading_calendar,
        stop_multiplier=backtest_config["atr"]["stop_multiplier"],
        target_multiplier=backtest_config["atr"]["target_multiplier"],
        cost_bps_per_side=backtest_config["costs"]["cost_bps_per_side"],
        flat_position_size_pct=config["pead"]["flat_position_size_pct"],
    )
    pead_trades_path = processed_dir / "pead_trades.parquet"
    pead_trades.to_parquet(pead_trades_path, index=False)
    pead_returns = build_daily_portfolio_returns(pead_trades, prices, trading_calendar)
    pead_metrics = compute_economic_metrics(pead_returns, pead_trades)
    economic_rows.append({"series": "pead_only", **pead_metrics})
    logger.info("PEAD-only baseline: %d trades -> %s, mean net_return_pct=%.4f",
                len(pead_trades), pead_trades_path, pead_metrics["mean_net_return_pct"])

    # --- Buy-and-hold ---
    bh_returns = build_buy_and_hold_returns(prices, blend_returns.index.min(), blend_returns.index.max())
    bh_metrics = _returns_only_metrics(bh_returns)
    economic_rows.append({"series": "buy_and_hold", **bh_metrics})
    logger.info("Buy-and-hold: %d days, mean daily return=%.5f", len(bh_returns), bh_returns.mean())

    economic_metrics_path = reports_dir / "economic_metrics.csv"
    pd.DataFrame(economic_rows).to_csv(economic_metrics_path, index=False)
    logger.info("Economic metrics summary -> %s", economic_metrics_path)

    logger.info("=== Stage 7: Evaluation complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 7 (evaluation) of the pipeline.")
    parser.add_argument("--config", default="config/evaluation.yaml")
    args = parser.parse_args()
    main(args.config)
