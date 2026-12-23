"""Robustness checks for H1/H2 and model performance. Reads Stage 5-6 outputs only;
changes nothing upstream.

Rules:
  - market benchmark: equal-weight universe daily return (or SPY with --spy)
  - clustering: by ISO entry week
  - confidence filter: |predicted_proba - 0.5| >= 0.05  (proba >= 0.55 or <= 0.45)
  - T-3 pre-announcement exit: last close BEFORE the announcement reaction

Usage:
    python scripts/run_robustness.py            # equal-weight market proxy
    python scripts/run_robustness.py --spy      # SPY via yfinance

Writes reports/robustness/robustness_summary.csv and reports/robustness/auc_by_year.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.costs import apply_transaction_costs  # noqa: E402
from src.backtest.trade_construction import simulate_trade_exit  # noqa: E402
from src.regime.calendar import build_trading_calendar, shift_trading_days  # noqa: E402

PROCESSED = Path("data/processed")
RAW = Path("data/raw")
OUT = Path("reports/robustness")
COST_BPS_PER_SIDE = 5.0
CONFIDENCE_MARGIN = 0.05


def market_index(prices: pd.DataFrame, use_spy: bool) -> pd.Series:
    """Cumulative market level indexed by date."""
    if use_spy:
        import yfinance as yf
        spy = yf.download("SPY", start=prices["date"].min(), end=prices["date"].max() + pd.Timedelta(days=1),
                          auto_adjust=True, progress=False)["Close"].squeeze()
        spy.index = pd.to_datetime(spy.index).tz_localize(None)
        return spy / spy.iloc[0]
    close = prices.pivot(index="date", columns="ticker", values="close").sort_index()
    daily = close.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    return (1 + daily).cumprod()


def market_return(level: pd.Series, entry: pd.Series, exit_: pd.Series) -> np.ndarray:
    """Market return from entry close to exit close (last level on or before each date)."""
    idx = pd.DatetimeIndex(level.index).as_unit("ns")
    values = level.to_numpy()

    def at(dates: pd.Series) -> np.ndarray:
        pos = idx.searchsorted(pd.DatetimeIndex(dates).as_unit("ns"), side="right") - 1
        out = values[np.clip(pos, 0, None)].astype(float)
        out[pos < 0] = np.nan
        return out

    return at(exit_) / at(entry) - 1


def clustered_mean_test(values: np.ndarray, dates: pd.Series, weights: np.ndarray | None = None) -> dict:
    """Mean > 0, standard errors clustered by entry week. One-sided p."""
    ok = ~np.isnan(values)
    y, groups = values[ok], pd.factorize(pd.to_datetime(dates[ok]).dt.strftime("%G-%V"))[0]
    X = np.ones(len(y))
    model = sm.WLS(y, X, weights=weights[ok]) if weights is not None else sm.OLS(y, X)
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    t = float(fit.tvalues[0])
    p_two = float(fit.pvalues[0])
    return {"n": int(ok.sum()), "mean_pct": 100 * float(fit.params[0]), "t_clustered": t,
            "p_one_sided": p_two / 2 if t > 0 else 1 - p_two / 2}


def pre_announcement_t3(t3: pd.DataFrame, events: pd.DataFrame, prices: pd.DataFrame,
                        calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Re-simulate T-3 trades with the same stop/target, but force exit at the last close
    before the announcement reaction (day before for before-open reports, the
    announcement day's close for after-close reports)."""
    t3 = t3.merge(events[["ticker", "earnings_date", "before_open"]], on=["ticker", "earnings_date"], how="left")
    by_ticker = {k: g.set_index("date") for k, g in prices.groupby("ticker")}
    rows = []
    for r in t3.itertuples(index=False):
        offset = -1 if r.before_open else 0
        cutoff = shift_trading_days(r.earnings_date, offset, calendar)
        if cutoff is None or cutoff <= r.entry_date:
            continue
        tp = by_ticker.get(r.ticker)
        if tp is None or cutoff not in tp.index:
            continue
        exit_px, exit_dt, reason = simulate_trade_exit(
            r.entry_date, cutoff, r.direction, r.stop_price, r.target_price, tp, calendar)
        raw = (exit_px - r.entry_price) / r.entry_price
        gross = raw if r.direction == "long" else -raw
        rows.append({"ticker": r.ticker, "entry_date": r.entry_date, "exit_date": exit_dt,
                     "direction": r.direction, "exit_reason": reason,
                     "net_return_pct": apply_transaction_costs(gross, COST_BPS_PER_SIDE),
                     "position_size_pct": r.position_size_pct, "predicted_proba": r.predicted_proba})
    return pd.DataFrame(rows)


def h5_time_clustered(pead: pd.DataFrame, regime_events: pd.DataFrame) -> list[dict]:
    """H5's regression (PEAD return on surprise x risk-off) with standard errors clustered by
    ticker (as in the main H5 test), by entry week, by entry month, and by ticker and
    month together. The risk-off regime is a time-level variable, so time clustering is the
    stricter check. One-sided p-values (H: interaction > 0)."""
    from src.hypotheses.h5 import winsorize_surprise

    d = pead.merge(regime_events[["ticker", "earnings_date", "eps_surprise_pct", "favorable_regime_t0"]],
                   on=["ticker", "earnings_date"], how="left").dropna(subset=["eps_surprise_pct"])
    d["sue"] = winsorize_surprise(d["eps_surprise_pct"], 0.01, 0.99)
    d["risk_off"] = (~d["favorable_regime_t0"].astype(bool)).astype(float)
    d["interaction"] = d["sue"] * d["risk_off"]
    X = sm.add_constant(d[["sue", "risk_off", "interaction"]])
    y = d["net_return_pct"]
    ticker = pd.factorize(d["ticker"])[0]
    week = pd.factorize(d["entry_date"].dt.strftime("%G-%V"))[0]
    month = pd.factorize(d["entry_date"].dt.strftime("%Y-%m"))[0]
    rows = []
    for label, groups in (("ticker", ticker), ("entry_week", week), ("entry_month", month),
                          ("ticker_and_month", np.column_stack([ticker, month]))):
        fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
        t = float(fit.tvalues["interaction"])
        p_two = float(fit.pvalues["interaction"])
        rows.append({"test": f"h5_clustered_by_{label}", "signal": "pead", "n": int(len(d)),
                     "mean_pct": float(fit.params["interaction"]), "t_clustered": t,
                     "p_one_sided": p_two / 2 if t > 0 else 1 - p_two / 2})
    return rows


def auc_tables(horizon: str) -> tuple[pd.DataFrame, dict]:
    p = pd.read_parquet(PROCESSED / f"predictions_{horizon}.parquet").dropna(subset=["label", "forward_return_pct"])
    per_year = [{"horizon": horizon, "test_year": y, "auc": roc_auc_score(g["label"], g["predicted_proba"]), "n": len(g)}
                for y, g in p.groupby("test_year")]
    per_year.append({"horizon": horizon, "test_year": "pooled",
                     "auc": roc_auc_score(p["label"], p["predicted_proba"]), "n": len(p)})
    # Within-week AUC: label = beat the same week's median return (removes market timing).
    p["week"] = pd.to_datetime(p["entry_date"]).dt.strftime("%G-%V")
    p["beat_week"] = (p["forward_return_pct"] > p.groupby("week")["forward_return_pct"].transform("median")).astype(int)
    aucs, sizes = [], []
    for _, g in p.groupby("week"):
        if len(g) >= 20 and g["beat_week"].nunique() == 2:
            aucs.append(roc_auc_score(g["beat_week"], g["predicted_proba"]))
            sizes.append(len(g))
    aucs = np.array(aucs)
    within = {"test": "within_week_auc", "signal": horizon, "n": len(aucs),
              "mean_pct": float(np.average(aucs, weights=sizes)),
              "t_clustered": float((aucs.mean() - 0.5) / (aucs.std(ddof=1) / np.sqrt(len(aucs)))),
              "p_one_sided": np.nan}
    return pd.DataFrame(per_year), within


def main(use_spy: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(RAW / "prices.parquet")
    events = pd.read_parquet(PROCESSED / "events.parquet")
    calendar = build_trading_calendar(prices)
    level = market_index(prices, use_spy)

    trades = {name: pd.read_parquet(PROCESSED / f"{file}.parquet")
              for name, file in [("t3", "trades_t3"), ("t0", "trades_t0"), ("pead", "pead_trades")]}
    trades["t3_pre_announcement"] = pre_announcement_t3(trades["t3"], events, prices, calendar)

    results = []

    def record(test: str, signal: str, res: dict) -> None:
        results.append({"test": test, "signal": signal, **res})

    for name, t in trades.items():
        sign = np.where(t["direction"] == "long", 1.0, -1.0)
        mkt = market_return(level, t["entry_date"], t["exit_date"])
        t = t.assign(excess_return_pct=t["net_return_pct"].to_numpy() - sign * mkt)
        trades[name] = t
        record("raw_vs_zero", name, clustered_mean_test(t["net_return_pct"].to_numpy(), t["entry_date"]))
        record("market_adjusted", name, clustered_mean_test(t["excess_return_pct"].to_numpy(), t["entry_date"]))
        for side in ("long", "short"):
            s = t[t["direction"] == side]
            record(f"market_adjusted_{side}", name, clustered_mean_test(s["excess_return_pct"].to_numpy(), s["entry_date"]))
        if "predicted_proba" in t.columns:
            confident = t[(t["predicted_proba"] - 0.5).abs() >= CONFIDENCE_MARGIN]
            record("confident_raw", name, clustered_mean_test(confident["net_return_pct"].to_numpy(), confident["entry_date"]))
            record("confident_market_adjusted", name,
                   clustered_mean_test(confident["excess_return_pct"].to_numpy(), confident["entry_date"]))
            w = t["position_size_pct"].to_numpy()
            record("size_weighted_raw", name, clustered_mean_test(t["net_return_pct"].to_numpy(), t["entry_date"], w))
            record("size_weighted_market_adjusted", name,
                   clustered_mean_test(t["excess_return_pct"].to_numpy(), t["entry_date"], w))

    # H2 paired: T+0 minus PEAD on the same events.
    paired = trades["t0"].merge(trades["pead"], on=["ticker", "earnings_date"], suffixes=("", "_pead"))
    record("h2_paired_raw", "t0_minus_pead",
           clustered_mean_test((paired["net_return_pct"] - paired["net_return_pct_pead"]).to_numpy(), paired["entry_date"]))
    record("h2_paired_market_adjusted", "t0_minus_pead",
           clustered_mean_test((paired["excess_return_pct"] - paired["excess_return_pct_pead"]).to_numpy(),
                               paired["entry_date"]))

    results.extend(h5_time_clustered(trades["pead"], pd.read_parquet(PROCESSED / "regime_tagged_events.parquet")))

    auc_frames = []
    for horizon in ("t3", "t0"):
        per_year, within = auc_tables(horizon)
        auc_frames.append(per_year)
        results.append(within)

    summary = pd.DataFrame(results)
    summary.to_csv(OUT / "robustness_summary.csv", index=False)
    pd.concat(auc_frames).to_csv(OUT / "auc_by_year.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    print(pd.concat(auc_frames).round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spy", action="store_true", help="use SPY (yfinance) instead of the equal-weight proxy")
    main(parser.parse_args().spy)
