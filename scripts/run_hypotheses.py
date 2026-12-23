"""Entry point for the project's 6 final hypotheses (H1-H6) -- produces the actual
results reported in the paper.

Runs under the primary Python environment -- no hmmlearn/.venv312 needed.

Usage:
    python scripts/run_hypotheses.py --config config/hypoproject_testing.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import load_config
from src.evaluation.portfolio import (
    add_cash_interest, build_daily_capital_deployed, build_daily_portfolio_returns, excess_returns,
)
from src.ingestion.risk_free import load_daily_risk_free_rate
from src.evaluation.shap_importance import retrain_fold_models, strip_horizon_suffix
from src.hypotheses.h1 import test_h1
from src.hypotheses.h2 import test_h2
from src.hypotheses.h3 import compute_inverse_vol_weights, test_h3
from src.hypotheses.h4 import test_h4
from src.evaluation.sector_analysis import analyze_sectors
from src.hypotheses.h5 import test_h5, winsorize_surprise
from src.hypotheses.h6 import test_h6
from src.hypotheses.multiple_testing import apply_bh_correction
from src.logging_utils import get_logger
from src.models.folds import compute_exit_dates, generate_annual_folds
from src.models.search import expand_grid
from src.models.targets import compute_forward_return_labels, resolve_entry_dates
from src.regime.calendar import build_trading_calendar

logger = get_logger("run_hypotheses")


def main(config_path: str) -> None:
    config = load_config(config_path)
    model_config = load_config("config/model_search_space.yaml")
    models_config = load_config("config/models.yaml")
    regime_config = load_config("config/regime.yaml")
    evaluation_config = load_config("config/evaluation.yaml")

    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Hypotheses (H1-H6) starting ===")

    prices = pd.read_parquet(raw_dir / "prices.parquet")
    trading_calendar = build_trading_calendar(prices)
    features = pd.read_parquet(processed_dir / "features.parquet")
    regime_tagged_events = pd.read_parquet(processed_dir / "regime_tagged_events.parquet")
    with open(processed_dir / "selected_features.json", encoding="utf-8") as f:
        selected_features = json.load(f)

    t3_trades = pd.read_parquet(processed_dir / "trades_t3.parquet")
    t0_trades = pd.read_parquet(processed_dir / "trades_t0.parquet")
    pead_trades = pd.read_parquet(processed_dir / "pead_trades.parquet")

    bootstrap_config = config["bootstrap"]
    n_resamples = bootstrap_config["n_resamples"]
    random_state = bootstrap_config["random_state"]

    all_subtests: list[tuple[str, str, float, float]] = []  # (hypoproject, subtest, p_value, effect_size)

    # --- H1: Pre-Signal Returns ---
    h1_result = test_h1(t3_trades, n_resamples, random_state)
    all_subtests.append(("H1", "pre_signal_returns", h1_result["bootstrap_pvalue"], h1_result["mean"]))
    logger.info("H1: mean=%.4f bootstrap_p=%.4f", h1_result["mean"], h1_result["bootstrap_pvalue"])

    # --- H2: Post-Signal Returns vs PEAD ---
    h2_result = test_h2(t0_trades, pead_trades, n_resamples, random_state)
    all_subtests.append(("H2", "post_signal_vs_pead", h2_result["bootstrap_pvalue"], h2_result["mean_diff"]))
    logger.info("H2: mean_diff=%.4f bootstrap_p=%.4f", h2_result["mean_diff"], h2_result["bootstrap_pvalue"])

    # --- H3: Two Signals Beat One ---
    t3_returns = build_daily_portfolio_returns(t3_trades, prices, trading_calendar)
    t0_returns = build_daily_portfolio_returns(t0_trades, prices, trading_calendar)
    weight_t3, weight_t0 = compute_inverse_vol_weights(t3_returns, t0_returns)
    # Sharpe ratios are computed on returns in excess of the risk-free rate, with the
    # capital not allocated to open trades earning that rate (add_cash_interest), so
    # each excess series is r - deployed * rf.
    daily_rf = load_daily_risk_free_rate(raw_dir / "risk_free.csv", trading_calendar)
    t3_excess = excess_returns(add_cash_interest(
        t3_returns, build_daily_capital_deployed(t3_trades, trading_calendar), daily_rf), daily_rf)
    t0_excess = excess_returns(add_cash_interest(
        t0_returns, build_daily_capital_deployed(t0_trades, trading_calendar), daily_rf), daily_rf)
    aligned_returns = pd.concat([t3_excess, t0_excess], axis=1, keys=["t3", "t0"]).dropna()
    blend_returns = weight_t3 * aligned_returns["t3"] + weight_t0 * aligned_returns["t0"]
    logger.info("H3: blend weights -> t3=%.4f t0=%.4f", weight_t3, weight_t0)
    h3_config = config["h3"]
    h3_result = test_h3(
        blend_returns, t3_excess, t0_excess, h3_config["block_size_days"], n_resamples, random_state,
    )
    all_subtests.append((
        "H3", "blend_vs_t3", h3_result["blend_vs_t3"]["bootstrap_pvalue"], h3_result["blend_vs_t3"]["sharpe_diff"],
    ))
    all_subtests.append((
        "H3", "blend_vs_t0", h3_result["blend_vs_t0"]["bootstrap_pvalue"], h3_result["blend_vs_t0"]["sharpe_diff"],
    ))
    logger.info(
        "H3: blend_vs_t3 sharpe_diff=%.3f p=%.4f; blend_vs_t0 sharpe_diff=%.3f p=%.4f",
        h3_result["blend_vs_t3"]["sharpe_diff"], h3_result["blend_vs_t3"]["bootstrap_pvalue"],
        h3_result["blend_vs_t0"]["sharpe_diff"], h3_result["blend_vs_t0"]["bootstrap_pvalue"],
    )

    # --- H4: Macro Domain Dominance ---
    events_with_dates = resolve_entry_dates(
        regime_tagged_events, trading_calendar, regime_config["hmm"]["t_minus_offset_days"],
    )
    holding_period_days = models_config["target"]["holding_period_days"]
    folds = generate_annual_folds(
        model_config["fold_scheme"]["first_test_year"], model_config["fold_scheme"]["last_test_year"],
    )
    grid = expand_grid(model_config["xgboost_grid"])
    h4_n_resamples = config["h4"]["n_resamples"]

    for horizon in ("t3", "t0"):
        feature_columns = selected_features[horizon]
        entry_dates_only = events_with_dates[["ticker", "earnings_date", "t3_entry_date", "t0_entry_date"]]
        table = entry_dates_only.merge(
            features[["ticker", "earnings_date"] + feature_columns], on=["ticker", "earnings_date"],
        )
        table = table.rename(columns={f"{horizon}_entry_date": "entry_date"})
        table["exit_date"] = compute_exit_dates(table["entry_date"], trading_calendar, holding_period_days)
        labels_df = compute_forward_return_labels(
            table["ticker"], table["entry_date"], prices, trading_calendar, holding_period_days,
        )
        table["label"] = labels_df["label"].reset_index(drop=True)

        models = retrain_fold_models(
            table, feature_columns, "label", "entry_date", "exit_date", folds, grid,
            model_config["fold_scheme"]["inner_train_fraction"], model_config["random_state"],
        )
        macro_columns = [
            c for c in feature_columns if strip_horizon_suffix(c) in evaluation_config["feature_domains"]["macro"]
        ]
        other_columns = [
            c for c in feature_columns if strip_horizon_suffix(c) not in evaluation_config["feature_domains"]["macro"]
        ]
        h4_result = test_h4(
            models, table, feature_columns, folds, "entry_date", "label",
            macro_columns, other_columns, h4_n_resamples, random_state,
        )
        all_subtests.append(("H4", horizon, h4_result["bootstrap_pvalue"], h4_result["mean_diff"]))
        logger.info(
            "H4 %s: mean_diff=%.4f p=%.4f", horizon, h4_result["mean_diff"], h4_result["bootstrap_pvalue"],
        )

    # --- H5: Regime Asymmetry in PEAD ---
    h5_trades = pead_trades.merge(
        regime_tagged_events[["ticker", "earnings_date", "eps_surprise_pct", "favorable_regime_t0"]],
        on=["ticker", "earnings_date"], how="left",
    )
    h5_trades = h5_trades.dropna(subset=["eps_surprise_pct"])
    h5_trades["sue"] = winsorize_surprise(h5_trades["eps_surprise_pct"], 0.01, 0.99)
    h5_trades["risk_off"] = ~h5_trades["favorable_regime_t0"]
    h5_result = test_h5(h5_trades)
    all_subtests.append(("H5", "regime_asymmetry", h5_result["p_value"], h5_result["coef"]))
    logger.info("H5: interaction coef=%.4f p=%.4f", h5_result["coef"], h5_result["p_value"])

    # --- H6: Asymmetric Response to Misses ---
    h6_events = regime_tagged_events[
        ["ticker", "earnings_date", "eps_surprise_pct", "favorable_regime_t0"]
    ].merge(
        features[["ticker", "earnings_date", "announcement_day_return_pct_t0"]], on=["ticker", "earnings_date"],
    )
    h6_events = h6_events.dropna(subset=["eps_surprise_pct", "announcement_day_return_pct_t0"])
    h6_events = h6_events[h6_events["eps_surprise_pct"] != 0]  # exclude exact-zero: neither beat nor miss
    h6_events["surprise_direction"] = h6_events["eps_surprise_pct"].apply(lambda x: 1.0 if x > 0 else -1.0)
    h6_events["reaction_magnitude"] = h6_events["announcement_day_return_pct_t0"].abs()

    h6_result = test_h6(h6_events, n_resamples, random_state)
    all_subtests.append(("H6", "magnitude", h6_result["bootstrap_pvalue"], h6_result["mean_diff"]))
    logger.info("H6: mean_diff=%.4f p=%.4f", h6_result["mean_diff"], h6_result["bootstrap_pvalue"])

    # --- Multiple-testing correction across the WHOLE family (H1-H6), applied exactly once ---
    p_values = [s[2] for s in all_subtests]
    correction = apply_bh_correction(p_values, config["multiple_testing"]["alpha"])

    summary_rows = []
    for (hypoproject, subtest, p_value, effect_size), (_, row) in zip(all_subtests, correction.iterrows()):
        summary_rows.append({
            "hypoproject": hypoproject, "subtest": subtest, "p_value": p_value,
            "q_value": row["q_value"], "supported": bool(row["supported"]), "effect_size": effect_size,
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = reports_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(
        "Hypoproject summary (%d sub-tests, %d supported) -> %s",
        len(summary_df), summary_df["supported"].sum(), summary_path,
    )

    # --- Supporting analysis for H1 and H2 (outside the BH family): sector breadth per signal ---
    ticker_sectors = regime_tagged_events[["ticker", "gics_sector"]].drop_duplicates()
    sector_config = config["sector_analysis"]
    sector_rows = []
    for signal, signal_trades in (("T-3", t3_trades), ("T+0", t0_trades)):
        sector_result = analyze_sectors(
            signal_trades.merge(ticker_sectors, on="ticker", how="left"), "gics_sector",
            sector_config["min_trade_count"], n_resamples, random_state,
        )
        for sector, result in sector_result["sector_results"].items():
            row = {"signal": signal, "test": "sector_mean", "sector": sector, "n_trades": result["n_trades"]}
            if not result["inconclusive"]:
                row.update({
                    "statistic": result["test_result"]["mean"],
                    "p_value": result["test_result"]["bootstrap_pvalue"],
                })
            sector_rows.append(row)
        kruskal = sector_result["kruskal_result"]
        if kruskal is not None:
            sector_rows.append({
                "signal": signal, "test": "kruskal_wallis", "sector": "all",
                "n_trades": len(signal_trades), "statistic": kruskal["statistic"], "p_value": kruskal["p_value"],
            })
            logger.info(
                "Sector analysis %s: Kruskal-Wallis=%.3f p=%.4f", signal, kruskal["statistic"], kruskal["p_value"],
            )
    sector_path = reports_dir / "sector_analysis.csv"
    pd.DataFrame(sector_rows).to_csv(sector_path, index=False)
    logger.info("Sector analysis (supporting H1/H2) -> %s", sector_path)

    logger.info("=== Hypotheses (H1-H6) complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the project's 6 final hypotheses.")
    parser.add_argument("--config", default="config/hypoproject_testing.yaml")
    args = parser.parse_args()
    main(args.config)
