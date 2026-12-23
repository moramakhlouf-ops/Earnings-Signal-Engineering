"""Project figures and statistics tables.

Reads the pipeline outputs (Stages 2-8) and writes publication-ready figures (PNG,
300 dpi) to reports/figures/ and supporting statistics tables (CSV) to
reports/figures/tables/. Changes nothing upstream.

Usage:
    python scripts/run_figures.py            # equal-weight universe as market benchmark
    python scripts/run_figures.py --spy      # SPY via yfinance as market benchmark

Figures that need an optional input (SHAP output from Stage 7) are skipped with a
message if that input is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_robustness import market_index, market_return, pre_announcement_t3  # noqa: E402
from src.evaluation.portfolio import (  # noqa: E402
    add_cash_interest, build_daily_capital_deployed, build_daily_portfolio_returns, compute_sortino_ratio,
    excess_returns,
)
from src.hypotheses.h3 import compute_inverse_vol_weights  # noqa: E402
from src.ingestion.risk_free import load_daily_risk_free_rate  # noqa: E402
from src.regime.calendar import build_trading_calendar  # noqa: E402

PROCESSED = Path("data/processed")
RAW = Path("data/raw")
EVAL = Path("reports/evaluation")
HYP = Path("reports/hypotheses")
OUT = Path("reports/figures")
TABLES = OUT / "tables"

# Palette: fixed categorical order (validated reference palette), neutral grey for the benchmark.
C_T3, C_T0, C_PEAD, C_BLEND = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
C_MARKET = "#8c8b86"
C_POS, C_NEG = "#2a78d6", "#e34948"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
SIGNAL_COLORS = {"T-3": C_T3, "T+0": C_T0, "PEAD": C_PEAD, "Blend": C_BLEND, "Market": C_MARKET}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "axes.labelcolor": INK2, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 9, "lines.linewidth": 2, "text.color": INK,
})

_index: list[dict] = []
MARKET_NAME = "equal-weight universe"
DAILY_RF: pd.Series | None = None  # daily risk-free rate, set in main()


def save(fig: plt.Figure, name: str, caption: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    _index.append({"figure": f"{name}.png", "caption": caption})
    print(f"  {name}.png")


def save_table(df: pd.DataFrame, name: str) -> None:
    """Write a statistics table. Numbers are rounded to 4 decimals; columns holding the
    average net return per trade are named avg_per_trade_pct (percent, per trade)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df = df.rename(columns={"mean_pct": "avg_per_trade_pct", "excess_mean_pct": "excess_avg_per_trade_pct"})
    df.round(4).to_csv(TABLES / f"{name}.csv", index=False)
    print(f"  tables/{name}.csv")


def mean_ci(x: pd.Series) -> tuple[float, float]:
    x = pd.Series(x).dropna()
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


# --------------------------------------------------------------------------------------
# Diagrams
# --------------------------------------------------------------------------------------

def _box(ax, xy, w, h, text, fc, ec, fontsize=9, bold=False):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize,
            color=INK, fontweight="bold" if bold else "normal", wrap=True)


def _arrow(ax, start, end, color=INK2, label=None, label_offset=(0, 0.02)):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, lw=1.2, color=color))
    if label:
        ax.text((start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1],
                label, ha="center", va="bottom", fontsize=8.5, color=INK2, fontweight="bold")


def fig_conceptual_framework() -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(-0.02, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")
    light = {"macro": "#e8f1fc", "earn": "#fdece4", "tech": "#e4f6ef", "model": "#f3f2ee", "out": "#eceafa"}

    ax.text(0.10, 0.96, "Independent variables\n(engineered features)", ha="center", va="top",
            fontsize=10, fontweight="bold", color=INK2)
    ax.text(0.47, 0.96, "Signal engine", ha="center", va="top", fontsize=10, fontweight="bold", color=INK2)
    ax.text(0.85, 0.96, "Dependent variables\n(outcomes)", ha="center", va="top", fontsize=10,
            fontweight="bold", color=INK2)

    _box(ax, (0.0, 0.66), 0.2, 0.18, "Macro & regime\nHMM state, confidence,\nVIX, term & credit spread,\ninflation, GDP growth",
         light["macro"], C_T3, 8.5)
    _box(ax, (0.0, 0.41), 0.2, 0.18, "Earnings history\nsurprise mean & std (4Q),\nbeat streak, days since last,\nsurprise direction (T+0)",
         light["earn"], C_T0, 8.5)
    _box(ax, (0.0, 0.16), 0.2, 0.18, "Technical\nreturns 5-60d, SMA gaps,\nATR, RSI, volume ratio,\nannouncement reaction (T+0)",
         light["tech"], C_PEAD, 8.5)

    _box(ax, (0.33, 0.56), 0.28, 0.2, "T-3 signal\nXGBoost, entered 3 days\nbefore the announcement", light["model"], C_T3, 9, True)
    _box(ax, (0.33, 0.24), 0.28, 0.2, "T+0 signal\nXGBoost, entered on the\nannouncement reaction day", light["model"], C_T0, 9, True)

    _box(ax, (0.73, 0.70), 0.25, 0.13, "Pre-announcement returns\n(H1)", light["out"], C_BLEND, 9)
    _box(ax, (0.73, 0.50), 0.25, 0.13, "Post-announcement returns\nvs PEAD (H2)", light["out"], C_BLEND, 9)
    _box(ax, (0.73, 0.30), 0.25, 0.13, "Blended risk-adjusted return\n(H3, Sharpe ratio)", light["out"], C_BLEND, 9)
    _box(ax, (0.73, 0.10), 0.25, 0.13, "Earnings reaction & drift\n(H5, H6)", light["out"], C_BLEND, 9)

    for y in (0.75, 0.50, 0.25):
        _arrow(ax, (0.20, y), (0.33, 0.66))
        _arrow(ax, (0.20, y), (0.33, 0.34))
    ax.text(0.265, 0.84, "H4: relative\ncontribution", ha="center", fontsize=8.5, color=INK2, fontweight="bold")

    _arrow(ax, (0.61, 0.66), (0.73, 0.765), label="H1")
    _arrow(ax, (0.61, 0.34), (0.73, 0.565), label="H2")
    _arrow(ax, (0.61, 0.62), (0.73, 0.365))
    _arrow(ax, (0.61, 0.30), (0.73, 0.345), label="H3")
    _arrow(ax, (0.61, 0.28), (0.73, 0.165))

    _box(ax, (0.33, 0.02), 0.28, 0.1, "Moderators: macro regime (H5),\nsurprise sign (H6)",
         "#ffffff", INK2, 8)
    _arrow(ax, (0.61, 0.07), (0.73, 0.14))
    ax.set_title("Conceptual Framework", loc="left", pad=6)
    save(fig, "fig01_conceptual_framework",
         "Conceptual framework: engineered feature domains feed two ML signals whose outcomes are tested in H1-H6.")


def fig_pipeline() -> None:
    stages = ["1. Ingestion\nprices, earnings\nmacro, universe", "2. Regime\n2-state HMM\n(causal filter)",
              "3. Features\nmacro, earnings\ntechnical", "4. Selection\ncorrelation +\nimportance",
              "5. Training\nwalk-forward XGBoost\n+ embargo", "6. Backtest\nATR stop/target\n5 bps per side",
              "7. Evaluation\nmetrics, SHAP\nstationarity", "8. Hypotheses\nH1-H6\nBH correction"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.axis("off")
    w, h = 0.8, 0.62
    for i, s in enumerate(stages):
        row, col = divmod(i, 4)
        x, y = col + 0.1, 1.15 - row * 1.0
        _box(ax, (x, y), w, h, s, "#e8f1fc" if row == 0 else "#f3f2ee", C_T3 if row == 0 else C_T0, 9)
        if col < 3:
            _arrow(ax, (x + w, y + h / 2), (x + 1.0, y + h / 2))
    _arrow(ax, (3.5, 1.15), (0.5, 0.77))
    ax.text(0.1, 1.9, "Data and features", fontsize=9.5, color=INK2, fontweight="bold")
    ax.text(0.1, 0.05, "Modelling, trading and testing", fontsize=9.5, color=INK2, fontweight="bold")
    ax.set_title("Research Pipeline", loc="left")
    save(fig, "fig02_research_pipeline", "End-to-end research pipeline from data ingestion to hypoproject testing.")


def fig_walk_forward(events: pd.DataFrame) -> None:
    """Data span 2015-2025 and the expanding-window walk-forward split (one row per test year)."""
    years = list(range(2015, 2026))
    test_years = list(range(2018, 2026))
    ev = events.copy()
    ev["year"] = pd.to_datetime(ev["earnings_date"]).dt.year
    counts = ev[ev["year"].between(2015, 2025)].groupby("year").size().reindex(years, fill_value=0)

    fig, ax = plt.subplots(figsize=(11, 5.6))
    c_train, c_test, c_unused = "#9ec5f4", C_T0, "#f0efec"
    for r, ty in enumerate(test_years):
        y = len(test_years) - r
        for yr in years:
            color = c_train if yr < ty else c_test if yr == ty else c_unused
            ax.add_patch(FancyBboxPatch((yr - 0.45, y - 0.36), 0.9, 0.72, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=color, ec=SURFACE, lw=1.5))
        ax.text(2014.3, y, f"Fold {r + 1}: test {ty}", ha="right", va="center", fontsize=9, color=INK)
        ax.text(ty, y, "test", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    for yr in years:
        ax.text(yr, 0.15, f"{counts[yr]:,}", ha="center", va="center", fontsize=8, color=INK2)
    ax.text(2014.3, 0.15, "Earnings events", ha="right", va="center", fontsize=9, color=INK2)
    ax.plot([2014.55, 2017.45], [len(test_years) + 0.75] * 2, color=C_T3, lw=2)
    ax.text(2016, len(test_years) + 0.95, "2015-2017: initial training only", ha="center", fontsize=9, color=C_T3)
    ax.plot([2017.55, 2025.45], [len(test_years) + 0.75] * 2, color=C_T0, lw=2)
    ax.text(2021.5, len(test_years) + 0.95, "2018-2025: out-of-sample test period (all reported results)",
            ha="center", fontsize=9, color=C_T0)
    ax.set_xlim(2012.2, 2025.6)
    ax.set_ylim(-0.4, len(test_years) + 1.4)
    ax.set_xticks(years)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=c_train, label="Training data (all prior years, embargoed)"),
                       Patch(fc=c_test, label="Test year (never seen in training)"),
                       Patch(fc=c_unused, label="Not yet available")],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    ax.set_title("Data Span and Expanding-Window Walk-Forward Split", loc="left", pad=12)
    save(fig, "fig28_walk_forward_split",
         "Data span (2015-2025) and the expanding-window walk-forward design: each test year is predicted by a model "
         "trained only on prior years; 2015-2017 serve as the initial training window. Numbers show earnings events per year.")
    save_table(pd.DataFrame({"year": years, "events": counts.values,
                             "role": ["initial training" if y < 2018 else "test (and training for later folds)" for y in years]}),
               "walk_forward_split")


# --------------------------------------------------------------------------------------
# Sample and data
# --------------------------------------------------------------------------------------

def fig_sample(events: pd.DataFrame) -> None:
    ev = events.copy()
    ev["year"] = pd.to_datetime(ev["earnings_date"]).dt.year
    ev = ev[(ev["year"] >= 2015) & (ev["year"] <= 2025)]
    by_year = ev.groupby("year").size()
    by_sector = ev.groupby("gics_sector").size().sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    colors = [C_T3 if y >= 2018 else "#9ec5f4" for y in by_year.index]
    ax.bar(by_year.index, by_year.values, color=colors, width=0.7, edgecolor=SURFACE, linewidth=1)
    ax.set_title("Earnings Events per Year", loc="left")
    ax.set_ylabel("Events")
    ax.set_xticks(by_year.index)
    ax.tick_params(axis="x", rotation=45)
    ax.text(2016, by_year.max() * 1.02, "training only", ha="center", fontsize=8.5, color=INK2)
    ax.text(2021.5, by_year.max() * 1.02, "out-of-sample test years", ha="center", fontsize=8.5, color=INK2)
    ax.set_ylim(0, by_year.max() * 1.12)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    ax.barh(by_sector.index, by_sector.values, color=C_T3, height=0.65)
    for i, v in enumerate(by_sector.values):
        ax.text(v + by_sector.max() * 0.01, i, f"{v:,}", va="center", fontsize=8, color=INK2)
    ax.set_title("Earnings Events by GICS Sector", loc="left")
    ax.set_xlabel("Events")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig03_sample_profile", "Sample profile: earnings events per year (2015-2025) and per GICS sector.")

    save_table(pd.DataFrame({"year": by_year.index, "events": by_year.values}), "sample_events_by_year")
    save_table(pd.DataFrame({"gics_sector": by_sector.index[::-1], "events": by_sector.values[::-1]}),
               "sample_events_by_sector")


def fig_surprises(events: pd.DataFrame) -> None:
    ev = events.dropna(subset=["eps_surprise_pct"]).copy()
    ev["year"] = pd.to_datetime(ev["earnings_date"]).dt.year
    ev = ev[(ev["year"] >= 2015) & (ev["year"] <= 2025)]
    ev["outcome"] = np.select([ev["eps_surprise_pct"] > 0, ev["eps_surprise_pct"] < 0], ["Beat", "Miss"], "In line")
    share = ev.groupby(["year", "outcome"]).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0) * 100
    share = share[[c for c in ["Beat", "In line", "Miss"] if c in share.columns]]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bottom = np.zeros(len(share))
    colors = {"Beat": C_T3, "In line": "#c9c8c2", "Miss": C_NEG}
    for col in share.columns:
        ax.bar(share.index, share[col], bottom=bottom, color=colors[col], width=0.7, label=col,
               edgecolor=SURFACE, linewidth=1.5)
        bottom += share[col].to_numpy()
    for x, v in zip(share.index, share["Beat"]):
        ax.text(x, v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
    ax.set_ylabel("Share of events (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(share.index)
    ax.set_title("EPS Surprise Outcomes by Year", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.grid(axis="x", visible=False)
    save(fig, "fig04_surprise_outcomes", "Share of earnings beats, in-line results and misses per year.")

    desc = ev.groupby("outcome")["eps_surprise_pct"].describe().reset_index()
    save_table(desc, "surprise_descriptives")


def fig_regime_timeline(macro: pd.DataFrame, regime_events: pd.DataFrame) -> None:
    vix = macro[["date", "VIXCLS"]].dropna()
    vix = vix[(vix["date"] >= "2015-01-01") & (vix["date"] <= "2025-12-31")]
    reg = regime_events[["earnings_date", "favorable_regime_t0"]].copy()
    reg["date"] = pd.to_datetime(reg["earnings_date"])
    daily = reg.groupby("date")["favorable_regime_t0"].mean().sort_index()
    risk_off = (daily < 0.5).astype(int)

    fig, ax = plt.subplots(figsize=(12, 4))
    in_block, start = False, None
    for d, v in risk_off.items():
        if v and not in_block:
            in_block, start = True, d
        elif not v and in_block:
            ax.axvspan(start, d, color="#fbe3e2", lw=0)
            in_block = False
    if in_block:
        ax.axvspan(start, risk_off.index[-1], color="#fbe3e2", lw=0)
    ax.plot(vix["date"], vix["VIXCLS"], color=C_T3, lw=1.2)
    ax.set_ylabel("VIX level")
    ax.set_title("VIX and HMM Risk-Off Regime (shaded), 2015-2025", loc="left")
    ax.text(0.01, 0.93, "shaded = risk-off (unfavorable) regime at announcement dates", transform=ax.transAxes,
            fontsize=8.5, color=INK2)
    save(fig, "fig05_regime_timeline", "VIX with periods classified by the HMM as risk-off (unfavorable) shaded.")

    counts = regime_events["favorable_regime_t0"].value_counts().rename({True: "favorable", False: "risk-off"})
    save_table(counts.rename_axis("regime").reset_index(name="events"), "regime_event_counts")


# --------------------------------------------------------------------------------------
# Model performance
# --------------------------------------------------------------------------------------

def fig_auc(preds: dict[str, pd.DataFrame]) -> None:
    rows = []
    for name, p in preds.items():
        for y, g in p.groupby("test_year"):
            rows.append({"signal": name, "year": int(y), "auc": roc_auc_score(g["label"], g["predicted_proba"]), "n": len(g)})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 4.4))
    for name, color in (("T-3", C_T3), ("T+0", C_T0)):
        d = df[df["signal"] == name]
        ax.plot(d["year"], d["auc"], color=color, marker="o", ms=6, label=name,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(d["year"].iloc[-1] + 0.15, d["auc"].iloc[-1], name, color=INK2, fontsize=9, va="center")
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.text(2018, 0.502, "random (0.5)", fontsize=8.5, color=INK2, va="bottom")
    ax.set_ylabel("Out-of-sample AUC")
    ax.set_xticks(sorted(df["year"].unique()))
    ax.set_title("Out-of-Sample AUC by Test Year", loc="left")
    ax.legend(loc="upper left")
    save(fig, "fig06_auc_by_year", "Out-of-sample AUC per walk-forward test year for the T-3 and T+0 models.")

    pooled = [{"signal": n, "year": "pooled", "auc": roc_auc_score(p["label"], p["predicted_proba"]), "n": len(p)}
              for n, p in preds.items()]
    save_table(pd.concat([df, pd.DataFrame(pooled)]), "auc_by_year")

    fig, ax = plt.subplots(figsize=(5.2, 5))
    for name, color in (("T-3", C_T3), ("T+0", C_T0)):
        p = preds[name]
        fpr, tpr, _ = roc_curve(p["label"], p["predicted_proba"])
        ax.plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(p['label'], p['predicted_proba']):.3f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curves, Pooled 2018-2025", loc="left")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    save(fig, "fig07_roc_curves", "Pooled out-of-sample ROC curves for both signals.")


def fig_auc_vs_literature(preds: dict[str, pd.DataFrame]) -> None:
    """Out-of-sample predictive performance of this model next to published benchmarks.
    Literature values are as reported by the cited papers; ranges span their model variants."""
    rows = [
        {"label": "This model: T+0 (AUC)", "low": None, "high": None, "group": "project", "signal": "T+0",
         "source": "This model, pooled 2018-2025"},
        {"label": "This model: T-3 (AUC)", "low": None, "high": None, "group": "project", "signal": "T-3",
         "source": "This model, pooled 2018-2025"},
        {"label": "CNN on price images (accuracy)", "low": 52.5, "high": 53.6, "group": "returns",
         "source": "Jiang, Kelly & Xiu (2023), Journal of Finance, Table 2"},
        {"label": "Momentum (accuracy)", "low": 52.1, "high": 52.1, "group": "returns",
         "source": "Jiang, Kelly & Xiu (2023), Journal of Finance, Table 2"},
        {"label": "Short-term reversal (accuracy)", "low": 49.8, "high": 51.0, "group": "returns",
         "source": "Jiang, Kelly & Xiu (2023), Journal of Finance, Table 2"},
        {"label": "Earnings-change direction (AUC)", "low": 67.52, "high": 68.66, "group": "earnings",
         "source": "Chen, Cho, Dou & Lev (2022), Journal of Accounting Research"},
    ]
    for r in rows:
        if r["group"] == "project":
            p = preds[r["signal"]]
            v = 100 * roc_auc_score(p["label"], p["predicted_proba"])
            r["low"] = r["high"] = v
    df = pd.DataFrame(rows)
    df["mid"] = (df["low"] + df["high"]) / 2
    save_table(df[["label", "low", "high", "mid", "source"]], "auc_vs_literature")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(df))[::-1]
    for yi, r in zip(y, df.itertuples()):
        color = SIGNAL_COLORS[r.signal] if r.group == "project" else C_MARKET
        if r.high > r.low:
            ax.plot([r.low, r.high], [yi, yi], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter([r.mid], [yi], s=70, color=color, zorder=3, edgecolors=SURFACE, linewidths=1.5)
        txt = f"{r.mid:.1f}" if r.high == r.low else f"{r.low:.1f}-{r.high:.1f}"
        ax.text(r.high + 0.35, yi, txt, va="center", fontsize=8.5, color=INK2)
    ax.axvline(50, color=INK2, lw=1, ls="--")
    ax.text(50.15, y.max() + 0.55, "random (50)", fontsize=8.5, color=INK2)
    ax.axhspan(-0.5, 0.5, color="#f3f2ee", lw=0, zorder=0)
    ax.text(53.0, 0, "different target: company earnings, not stock returns", fontsize=8.5, color=INK2, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlim(48, 71)
    ax.set_ylim(-0.6, len(df) - 0.1)
    ax.set_xlabel("Out-of-sample AUC or directional accuracy (%)")
    ax.set_title("Predictive Performance: This Model vs Published Benchmarks", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig25_auc_vs_literature",
         "Out-of-sample AUC of the T-3 and T+0 models versus directional accuracy reported by Jiang, Kelly & Xiu (2023) "
         "and earnings-prediction AUC reported by Chen, Cho, Dou & Lev (2022). AUC and accuracy share a 50% random "
         "baseline but are different measures.")


def table_classification_metrics() -> None:
    """Classification metrics at the 0.5 threshold for every prediction set, next to a naive
    'always predict up' baseline (the class balance is ~58% up, so accuracy and up-class F1
    must be read against that baseline; balanced accuracy and macro F1 are balance-robust)."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                                 recall_score)
    rows = []
    for h, label in (("t3", "T-3"), ("t0", "T+0")):
        path = PROCESSED / f"predictions_{h}.parquet"
        if not path.exists():
            continue
        p = pd.read_parquet(path).dropna(subset=["label"])
        y, yh = p["label"].astype(int), p["predicted_label"].astype(int)
        for name, pred in ((label, yh), (f"{label}: always predict up", pd.Series(1, index=y.index))):
            rows.append({
                "model": name, "n": len(y), "up_share_actual": y.mean(), "up_share_predicted": pred.mean(),
                "auc": roc_auc_score(y, p["predicted_proba"]) if pred is yh else 0.5,
                "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
                "precision_up": precision_score(y, pred, zero_division=0), "recall_up": recall_score(y, pred),
                "f1_up": f1_score(y, pred), "precision_down": precision_score(y, pred, pos_label=0, zero_division=0),
                "recall_down": recall_score(y, pred, pos_label=0), "f1_down": f1_score(y, pred, pos_label=0),
                "f1_macro": f1_score(y, pred, average="macro"),
            })
    save_table(pd.DataFrame(rows), "classification_metrics")


def within_week_auc(p: pd.DataFrame) -> pd.DataFrame:
    p = p.dropna(subset=["forward_return_pct"]).copy()
    p["week"] = pd.to_datetime(p["entry_date"]).dt.strftime("%G-%V")
    p["beat"] = (p["forward_return_pct"] > p.groupby("week")["forward_return_pct"].transform("median")).astype(int)
    rows = []
    for w, g in p.groupby("week"):
        if len(g) >= 20 and g["beat"].nunique() == 2:
            rows.append({"week": w, "auc": roc_auc_score(g["beat"], g["predicted_proba"]), "n": len(g)})
    return pd.DataFrame(rows)


def fig_timing_vs_selection(preds: dict[str, pd.DataFrame]) -> None:
    rows = []
    for name, p in preds.items():
        w = within_week_auc(p)
        se = w["auc"].std(ddof=1) / np.sqrt(len(w))
        rows.append({"signal": name, "measure": "Pooled AUC\n(timing + selection)",
                     "auc": roc_auc_score(p["label"], p["predicted_proba"]), "ci": 0.0})
        rows.append({"signal": name, "measure": "Within-week AUC\n(selection only)",
                     "auc": float(np.average(w["auc"], weights=w["n"])), "ci": 1.96 * se})
    df = pd.DataFrame(rows)
    save_table(df.assign(measure=df["measure"].str.replace("\n", " ")), "auc_timing_vs_selection")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    measures = df["measure"].unique()
    x = np.arange(len(measures))
    for i, (name, color) in enumerate((("T-3", C_T3), ("T+0", C_T0))):
        d = df[df["signal"] == name]
        pos = x + (i - 0.5) * 0.36
        ax.bar(pos, d["auc"] - 0.5, bottom=0.5, width=0.34, color=color, label=name)
        ax.errorbar(pos, d["auc"], yerr=d["ci"], fmt="none", ecolor=INK, capsize=3, lw=1)
        for xp, v, e in zip(pos, d["auc"], d["ci"]):
            ax.text(xp, v + e + 0.002, f"{v:.3f}", ha="center", fontsize=8.5, color=INK2)
    ax.axhline(0.5, color=INK2, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(measures)
    ax.set_ylim(0.49, 0.57)
    ax.set_ylabel("AUC")
    ax.set_title("Market Timing vs Stock Selection", loc="left")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "fig08_auc_timing_vs_selection",
         "Pooled AUC versus AUC among stocks entered the same week (95% CI); the gap is market timing.")


# --------------------------------------------------------------------------------------
# Returns
# --------------------------------------------------------------------------------------

def fig_return_vs_market(trades: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, t in trades.items():
        for comp, col in (("Strategy return", "net_return_pct"), ("Market over same days", "market_move"),
                          ("Excess over market", "excess_return_pct")):
            m, ci = mean_ci(t[col] * 100)
            rows.append({"signal": name, "component": comp, "mean_pct": m, "ci95_pct": ci, "n": len(t)})
    df = pd.DataFrame(rows)
    save_table(df, "return_per_trade_vs_market")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    names = list(trades.keys())
    comps = ["Strategy return", "Market over same days", "Excess over market"]
    colors = {"Strategy return": C_T3, "Market over same days": C_MARKET, "Excess over market": C_T0}
    x = np.arange(len(names))
    for i, c in enumerate(comps):
        d = df[df["component"] == c].set_index("signal").loc[names]
        pos = x + (i - 1) * 0.27
        ax.bar(pos, d["mean_pct"], width=0.25, color=colors[c], label=c)
        ax.errorbar(pos, d["mean_pct"], yerr=d["ci95_pct"], fmt="none", ecolor=INK, capsize=3, lw=1)
        for xp, v, e in zip(pos, d["mean_pct"], d["ci95_pct"]):
            ax.text(xp, v + (e + 0.02 if v >= 0 else -e - 0.02), f"{v:+.4f}%", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Average net return per trade (%)")
    ax.set_title("Average Return per Trade vs the Market over the Same Days", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    ax.grid(axis="x", visible=False)
    save(fig, "fig09_return_per_trade_vs_market",
         "Mean net return per trade, the market's return over the same holding days, and the excess (95% CI).")
    return df


def open_trade_portfolio(t: pd.DataFrame, close: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    """Fully invested, equal-weight portfolio of all open trades: each day's return is the
    average signed daily return across trades open that day (0 when none are open).
    Round-trip cost is charged on the exit day."""
    sums: dict[pd.Timestamp, float] = {}
    counts: dict[pd.Timestamp, int] = {}
    pos_of = {d: i for i, d in enumerate(calendar)}
    for r in t.itertuples(index=False):
        s = 1.0 if r.direction == "long" else -1.0
        i0, i1 = pos_of.get(r.entry_date), pos_of.get(r.exit_date)
        if i0 is None or i1 is None or i1 <= i0 or r.ticker not in close.columns:
            continue
        prev = r.entry_price
        col = close[r.ticker]
        for i in range(i0 + 1, i1 + 1):
            d = calendar[i]
            today = r.exit_price if i == i1 else col.iat[i]
            if pd.isna(today):
                continue
            ret = s * (today / prev - 1)
            if i == i1:
                ret -= (r.gross_return_pct - r.net_return_pct)
            sums[d] = sums.get(d, 0.0) + ret
            counts[d] = counts.get(d, 0) + 1
            prev = today
    series = pd.Series(sums) / pd.Series(counts)
    series = series.sort_index()
    rng = calendar[(calendar >= series.index.min()) & (calendar <= series.index.max())]
    return series.reindex(rng, fill_value=0.0)


def perf_stats(r: pd.Series) -> dict:
    """Return/risk summary; Sharpe and Sortino use daily returns in excess of DAILY_RF."""
    equity = (1 + r).cumprod()
    years = len(r) / 252
    excess = excess_returns(r, DAILY_RF)
    return {"total_return_pct": 100 * (equity.iloc[-1] - 1),
            "annualized_return_pct": 100 * (equity.iloc[-1] ** (1 / years) - 1),
            "annualized_vol_pct": 100 * r.std(ddof=1) * np.sqrt(252),
            "sharpe": excess.mean() / excess.std(ddof=1) * np.sqrt(252) if excess.std() > 0 else np.nan,
            "sortino": compute_sortino_ratio(r, DAILY_RF),
            "max_drawdown_pct": 100 * (equity / equity.cummax() - 1).min()}


def fig_equity_curves(trades: dict[str, pd.DataFrame], prices: pd.DataFrame, calendar: pd.DatetimeIndex,
                      level: pd.Series) -> None:
    close = prices.pivot(index="date", columns="ticker", values="close").reindex(calendar)
    curves = {name: open_trade_portfolio(t, close, calendar) for name, t in trades.items()}
    start, end = max(c.index.min() for c in curves.values()), min(c.index.max() for c in curves.values())
    lv = level.reindex(calendar).ffill()
    mkt = lv.pct_change().fillna(0.0)
    curves["Market"] = mkt
    curves = {k: v.loc[start:end] for k, v in curves.items()}

    stats = pd.DataFrame([{"series": k, **perf_stats(v)} for k, v in curves.items()])
    save_table(stats, "portfolio_performance_open_trades")

    fig, ax = plt.subplots(figsize=(11, 5))
    for name, r in curves.items():
        eq = (1 + r).cumprod() * 100
        ax.plot(eq.index, eq, color=SIGNAL_COLORS[name], lw=2 if name != "Market" else 1.6,
                ls="-" if name != "Market" else "--", label=name)
        ax.text(eq.index[-1], eq.iloc[-1], f"  {name}", color=INK2, fontsize=8.5, va="center")
    ax.set_ylabel("Growth of 100")
    ax.set_title("Cumulative Return: Open-Trade Portfolios vs the Market, 2018-2025", loc="left", pad=18)
    ax.text(0.0, 1.0, f"Market = {MARKET_NAME}; each portfolio is fully invested, equally weighted across its open trades",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
    ax.legend(loc="upper left")
    save(fig, "fig10_cumulative_returns",
         "Growth of 100 for equal-weight portfolios of open trades per signal versus the market benchmark.")

    annual = pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in curves.items()}) * 100
    save_table(annual.rename_axis("year").reset_index(), "annual_returns")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(annual))
    k = len(annual.columns)
    for i, col in enumerate(annual.columns):
        ax.bar(x + (i - (k - 1) / 2) * 0.8 / k, annual[col], width=0.8 / k * 0.92, color=SIGNAL_COLORS[col], label=col)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(annual.index)
    ax.set_ylabel("Annual return (%)")
    ax.set_title("Annual Returns by Signal vs the Market", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=k)
    ax.grid(axis="x", visible=False)
    save(fig, "fig11_annual_returns", "Calendar-year returns of each open-trade portfolio and the market.")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    for name, r in curves.items():
        if name == "Market":
            continue
        eq = (1 + r).cumprod()
        ax.plot(eq.index, 100 * (eq / eq.cummax() - 1), color=SIGNAL_COLORS[name], lw=1.4, label=name)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Drawdowns of the Open-Trade Portfolios", loc="left")
    ax.legend(loc="lower left", ncol=3)
    save(fig, "fig12_drawdowns", "Peak-to-trough drawdown of each open-trade portfolio.")
    return curves


def fig_t3_dollars(trades: dict[str, pd.DataFrame], curves: dict[str, pd.Series]) -> None:
    """T-3 in dollars: profit per $10,000 trade versus the market over the same days, and the
    growth of a $100,000 account invested in T-3's open trades versus the market."""
    t = trades["T-3"]
    per_trade = pd.DataFrame([
        {"item": "T-3 trade", "usd_per_10k": 10_000 * t["net_return_pct"].mean()},
        {"item": "Market, same days", "usd_per_10k": 10_000 * t["market_move"].mean()},
        {"item": "T-3 excess", "usd_per_10k": 10_000 * t["excess_return_pct"].mean()},
    ])
    eq = {k: 100_000 * (1 + curves[k]).cumprod() for k in ("T-3", "Market")}
    stats = pd.DataFrame([{"series": k, "start_usd": 100_000, "end_usd": v.iloc[-1],
                           "gain_usd": v.iloc[-1] - 100_000, **perf_stats(curves[k])} for k, v in eq.items()])
    save_table(per_trade, "t3_dollars_per_trade")
    save_table(stats, "t3_dollars_account")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [0.8, 1.6]})
    ax = axes[0]
    colors = [C_T3, C_MARKET, C_T0]
    ax.bar(per_trade["item"], per_trade["usd_per_10k"], color=colors, width=0.6)
    for i, v in enumerate(per_trade["usd_per_10k"]):
        ax.text(i, v + 1.5, f"${v:,.0f}", ha="center", fontsize=9.5, color=INK)
    ax.set_ylabel("Average profit per $10,000 trade (USD)")
    ax.set_title("Per Trade (after costs)", loc="left")
    ax.set_ylim(0, per_trade["usd_per_10k"].max() * 1.2)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", labelsize=8.5)

    ax = axes[1]
    for k, color, ls in (("T-3", C_T3, "-"), ("Market", C_MARKET, "--")):
        v = eq[k]
        ax.plot(v.index, v, color=color, ls=ls, lw=2 if k == "T-3" else 1.6, label=k)
        ax.text(v.index[-1], v.iloc[-1], f"  ${v.iloc[-1] / 1000:,.0f}k", color=INK, fontsize=9, va="center")
    ax.axhline(100_000, color=INK2, lw=0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"${x / 1000:,.0f}k"))
    ax.set_ylabel("Account value (USD)")
    ax.set_title(f"$100,000 Invested, 2018-2025 (Market = {MARKET_NAME})", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig26_t3_dollars",
         f"T-3 in dollars: average profit per $10,000 trade versus the market over the same days, and growth of "
         f"$100,000 invested in T-3's open trades versus the market ({MARKET_NAME}), after costs.")


def fig_pre_vs_post(trades: dict[str, pd.DataFrame], curves: dict[str, pd.Series]) -> None:
    """Trading before the announcement (T-3) versus after it (T+0), year by year."""
    rows = []
    for name in ("T-3", "T+0"):
        t = trades[name]
        for y, g in t.groupby(t["entry_date"].dt.year):
            rows.append({"signal": name, "year": int(y), "mean_per_trade_pct": 100 * g["net_return_pct"].mean(),
                         "usd_per_10k": 10_000 * g["net_return_pct"].mean(), "n": len(g)})
    per_year = pd.DataFrame(rows)
    annual = pd.DataFrame({k: (1 + curves[k]).groupby(curves[k].index.year).prod() - 1 for k in ("T-3", "T+0")}) * 100
    wide = per_year.pivot(index="year", columns="signal", values="mean_per_trade_pct")
    summary = pd.DataFrame({"year": wide.index, "t3_per_trade_pct": wide["T-3"].values, "t0_per_trade_pct": wide["T+0"].values,
                            "t3_higher_per_trade": (wide["T-3"] > wide["T+0"]).values,
                            "t3_account_return_pct": annual["T-3"].reindex(wide.index).values,
                            "t0_account_return_pct": annual["T+0"].reindex(wide.index).values})
    summary["t3_higher_account"] = summary["t3_account_return_pct"] > summary["t0_account_return_pct"]
    save_table(summary, "pre_vs_post_by_year")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharex=True)
    x = np.arange(len(wide))
    for ax, (data, ylabel, title) in zip(axes, (
            (wide, "Average profit per $10,000 trade (USD)", "Per Trade"),
            (annual.reindex(wide.index), "Account return in the year (%)", "As a Portfolio"))):
        scale = 100 if data is wide else 1
        for i, (name, color) in enumerate((("T-3", C_T3), ("T+0", C_T0))):
            ax.bar(x + (i - 0.5) * 0.38, data[name] * scale, width=0.36, color=color,
                   label=f"{name} ({'before' if name == 'T-3' else 'after'} the announcement)")
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(wide.index)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    wins_trade = int(summary["t3_higher_per_trade"].sum())
    wins_acct = int(summary["t3_higher_account"].sum())
    axes[0].set_title(f"Per Trade  (T-3 higher in {wins_trade} of {len(summary)} years)", loc="left")
    axes[1].set_title(f"As a Portfolio  (T-3 higher in {wins_acct} of {len(summary)} years)", loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.suptitle("Trading Before vs After the Earnings Announcement", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    save(fig, "fig27_pre_vs_post_by_year",
         "T-3 (entered before the announcement) versus T+0 (entered after it): average profit per $10,000 trade and "
         "portfolio return, by year, after costs.")


def fig_return_distribution(trades: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, len(trades), figsize=(12, 3.8), sharey=True)
    bins = np.linspace(-20, 25, 61)
    for ax, (name, t) in zip(axes, trades.items()):
        r = (t["net_return_pct"] * 100).clip(-20, 25)
        ax.hist(r, bins=bins, color=SIGNAL_COLORS[name], edgecolor=SURFACE, linewidth=0.4)
        ax.axvline(r.mean(), color=INK, lw=1.2)
        ax.set_title(f"{name}  (avg per trade {t['net_return_pct'].mean() * 100:+.4f}%)", loc="left", fontsize=10)
        ax.set_xlabel("Net return per trade (%)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Trades")
    fig.suptitle("Distribution of Net Returns per Trade", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig13_return_distribution", "Distribution of net returns per trade (clipped at -20% / +25%).")

    rows = []
    for name, t in trades.items():
        r = t["net_return_pct"] * 100
        rows.append({"signal": name, "n": len(r), "avg_per_trade_pct": r.mean(), "median": r.median(), "std": r.std(),
                     "skew": r.skew(), "kurtosis": r.kurt(), "hit_rate_pct": 100 * (r > 0).mean(),
                     "min": r.min(), "max": r.max(), "long_share_pct": 100 * (t["direction"] == "long").mean()})
    save_table(pd.DataFrame(rows), "trade_return_descriptives")


def fig_exit_reasons(trades: dict[str, pd.DataFrame]) -> None:
    rows = []
    for name, t in trades.items():
        for reason, g in t.groupby("exit_reason"):
            rows.append({"signal": name, "exit_reason": reason, "share_pct": 100 * len(g) / len(t),
                         "mean_return_pct": 100 * g["net_return_pct"].mean(), "n": len(g)})
    df = pd.DataFrame(rows)
    save_table(df, "exit_reasons")

    fig, ax = plt.subplots(figsize=(8.5, 4))
    order = ["stop", "target", "time"]
    colors = {"stop": C_NEG, "target": C_T3, "time": "#c9c8c2"}
    names = list(trades.keys())
    left = np.zeros(len(names))
    for reason in order:
        vals = df[df["exit_reason"] == reason].set_index("signal").reindex(names)["share_pct"].fillna(0).to_numpy()
        ax.barh(names, vals, left=left, color=colors[reason], label=reason.capitalize(), height=0.55,
                edgecolor=SURFACE, linewidth=1.5)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v > 6:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if reason != "time" else INK)
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of trades (%)")
    ax.set_title("How Trades Exit: ATR Stop, Target or Time Limit", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    save(fig, "fig14_exit_reasons", "Share of trades closed at the ATR stop, the ATR target, or the 20-day limit.")


def fig_long_short(trades: dict[str, pd.DataFrame]) -> None:
    rows = []
    for name, t in trades.items():
        for side in ("long", "short"):
            s = t[t["direction"] == side]
            for label, col in (("Raw", "net_return_pct"), ("Excess over market", "excess_return_pct")):
                m, ci = mean_ci(s[col] * 100)
                rows.append({"signal": name, "side": side, "measure": label, "mean_pct": m, "ci95_pct": ci, "n": len(s)})
    df = pd.DataFrame(rows)
    save_table(df, "long_short_returns")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, measure in zip(axes, ("Raw", "Excess over market")):
        d = df[df["measure"] == measure]
        names = list(trades.keys())
        x = np.arange(len(names))
        for i, (side, color) in enumerate((("long", C_T3), ("short", C_T0))):
            dd = d[d["side"] == side].set_index("signal").loc[names]
            pos = x + (i - 0.5) * 0.36
            ax.bar(pos, dd["mean_pct"], width=0.34, color=color, label=side.capitalize())
            ax.errorbar(pos, dd["mean_pct"], yerr=dd["ci95_pct"], fmt="none", ecolor=INK, capsize=3, lw=1)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(f"{measure} Return per Trade", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Average net return per trade (%)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig15_long_vs_short", "Mean return per trade for long and short trades, raw and in excess of the market (95% CI).")


def fig_t3_pre_announcement(t3: pd.DataFrame, t3_pre: pd.DataFrame) -> None:
    rows = []
    for label, t in (("Held through announcement\n(as traded)", t3), ("Exited before announcement", t3_pre)):
        for comp, col in (("Raw", "net_return_pct"), ("Excess over market", "excess_return_pct")):
            m, ci = mean_ci(t[col] * 100)
            rows.append({"variant": label, "measure": comp, "mean_pct": m, "ci95_pct": ci, "n": len(t)})
    df = pd.DataFrame(rows)
    save_table(df.assign(variant=df["variant"].str.replace("\n", " ")), "t3_pre_vs_through_announcement")

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    variants = df["variant"].unique()
    x = np.arange(len(variants))
    for i, (m, color) in enumerate((("Raw", C_T3), ("Excess over market", C_T0))):
        d = df[df["measure"] == m].set_index("variant").loc[variants]
        pos = x + (i - 0.5) * 0.36
        ax.bar(pos, d["mean_pct"], width=0.34, color=color, label=m)
        ax.errorbar(pos, d["mean_pct"], yerr=d["ci95_pct"], fmt="none", ecolor=INK, capsize=3, lw=1)
        for xp, v, e in zip(pos, d["mean_pct"], d["ci95_pct"]):
            ax.text(xp, v + (e + 0.02 if v >= 0 else -e - 0.02), f"{v:+.4f}%", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylabel("Average net return per trade (%)")
    ax.set_title("T-3 Signal: Where the Return Comes From", loc="left")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "fig16_t3_pre_vs_through",
         "T-3 trades as traded versus re-simulated to exit before the announcement reaction (95% CI).")


# --------------------------------------------------------------------------------------
# Hypoproject figures
# --------------------------------------------------------------------------------------

def fig_h3_sharpe(trades: dict[str, pd.DataFrame], prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> None:
    r3 = build_daily_portfolio_returns(trades["T-3"], prices, calendar)
    r0 = build_daily_portfolio_returns(trades["T+0"], prices, calendar)
    w3, w0 = compute_inverse_vol_weights(r3, r0)
    # Capital not allocated to open trades earns the risk-free rate.
    r3 = add_cash_interest(r3, build_daily_capital_deployed(trades["T-3"], calendar), DAILY_RF)
    r0 = add_cash_interest(r0, build_daily_capital_deployed(trades["T+0"], calendar), DAILY_RF)
    aligned = pd.concat([r3, r0], axis=1, keys=["t3", "t0"]).fillna(0.0)
    blend = w3 * aligned["t3"] + w0 * aligned["t0"]
    series = {"T-3": aligned["t3"], "T+0": aligned["t0"], "Blend": blend}
    df = pd.DataFrame([{"series": k, "weight": {"T-3": w3, "T+0": w0, "Blend": 1.0}[k], **perf_stats(v)}
                       for k, v in series.items()])
    save_table(df, "h3_sized_portfolio_performance")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(df["series"], df["sharpe"], color=[SIGNAL_COLORS[s] for s in df["series"]], width=0.55)
    for i, v in enumerate(df["sharpe"]):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=INK2)
    ax.set_ylabel("Annualized Sharpe ratio")
    ax.set_title(f"H3: Sharpe Ratio of Sized Portfolios\n(blend weights T-3 {w3:.2f} / T+0 {w0:.2f})", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig17_h3_sharpe", "H3: annualized Sharpe ratio of the confidence-sized T-3, T+0 and inverse-volatility blend portfolios.")


def fig_h4_shap() -> None:
    frames = []
    for h, label in (("t3", "T-3"), ("t0", "T+0")):
        path = EVAL / f"shap_{h}.csv"
        if not path.exists():
            print(f"  (skipped fig18: {path} not found - run Stage 7 first)")
            return
        df = pd.read_csv(path)
        df["signal"] = label
        frames.append(df)
    df = pd.concat(frames)
    save_table(df, "h4_shap_domain_importance")
    value_col = next((c for c in df.columns if "share" in c or "importance" in c or "mean" in c), None)
    domain_col = next((c for c in df.columns if "domain" in c), None)
    if value_col is None or domain_col is None:
        print("  (skipped fig18: unexpected SHAP file columns)")
        return
    piv = df.pivot_table(index=domain_col, columns="signal", values=value_col, aggfunc="sum")
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(piv))
    for i, (name, color) in enumerate((("T-3", C_T3), ("T+0", C_T0))):
        if name in piv:
            ax.bar(x + (i - 0.5) * 0.36, piv[name], width=0.34, color=color, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i).capitalize() for i in piv.index])
    ax.set_ylabel(value_col.replace("_", " "))
    ax.set_title("H4: SHAP Importance by Feature Domain", loc="left")
    ax.legend()
    ax.grid(axis="x", visible=False)
    save(fig, "fig18_h4_shap_domains", "H4: SHAP importance aggregated by feature domain for both signals.")


def fig_h4_correlation(features: pd.DataFrame, selected: dict) -> None:
    cols = selected["t0"]
    num = features[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [c.replace("_t0", "") for c in cols]
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Pearson correlation")
    ax.set_title("Correlation of Selected T+0 Features", loc="left")
    save(fig, "fig19_feature_correlation", "Pearson correlation matrix of the 27 selected T+0 features.")
    save_table(corr.reset_index().rename(columns={"index": "feature"}), "feature_correlation_t0")

    desc_rows = []
    for h in ("t3", "t0"):
        for c in selected[h]:
            s = pd.to_numeric(features[c], errors="coerce").astype(float)
            desc_rows.append({"horizon": h, "feature": c.rsplit("_", 1)[0], "n": int(s.notna().sum()),
                              "mean": s.mean(), "std": s.std(), "min": s.min(), "p25": s.quantile(0.25),
                              "median": s.median(), "p75": s.quantile(0.75), "max": s.max()})
    save_table(pd.DataFrame(desc_rows), "feature_descriptives")


def fig_sector_breadth(trades: dict[str, pd.DataFrame], sectors: pd.DataFrame) -> None:
    """Supporting analysis for H1 (T-3) and H2 (T+0): average net return per trade by GICS sector."""
    rows = []
    for signal in ("T-3", "T+0"):
        for sec, g in trades[signal].merge(sectors, on="ticker", how="left").groupby("gics_sector"):
            m, ci = mean_ci(g["net_return_pct"] * 100)
            rows.append({"signal": signal, "gics_sector": sec, "mean_pct": m, "ci95_pct": ci, "n": len(g)})
    df = pd.DataFrame(rows)
    save_table(df, "sector_returns_by_signal")
    order = df[df["signal"] == "T-3"].sort_values("mean_pct")["gics_sector"].tolist()

    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = np.arange(len(order))
    for signal, offset, color in (("T-3", 0.19, C_T3), ("T+0", -0.19, C_T0)):
        d = df[df["signal"] == signal].set_index("gics_sector").loc[order]
        ax.barh(y + offset, d["mean_pct"], height=0.36, color=color, label=f"{signal} signal")
        ax.errorbar(d["mean_pct"], y + offset, xerr=d["ci95_pct"], fmt="none", ecolor=INK, capsize=2, lw=0.9)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Average net return per trade (%)")
    ax.set_title("Return per Trade by GICS Sector, T-3 and T+0 Signals", loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "fig20_sector_breadth",
         "Average net return per trade by GICS sector for the T-3 and T+0 signals (95% CI), supporting H1 and H2.")


def fig_h6_asymmetry(events: pd.DataFrame, features: pd.DataFrame) -> None:
    df = events[["ticker", "earnings_date", "eps_surprise_pct"]].merge(
        features[["ticker", "earnings_date", "announcement_day_return_pct_t0"]], on=["ticker", "earnings_date"])
    df = df.dropna()
    df = df[df["eps_surprise_pct"] != 0]
    df["outcome"] = np.where(df["eps_surprise_pct"] > 0, "Beat", "Miss")
    df["magnitude"] = df["announcement_day_return_pct_t0"].abs()
    df["year"] = pd.to_datetime(df["earnings_date"]).dt.year
    df = df[(df["year"] >= 2015) & (df["year"] <= 2025)]

    overall = pd.DataFrame([{"outcome": o, "mean_abs_reaction_pct": mean_ci(g["magnitude"])[0],
                             "ci95_pct": mean_ci(g["magnitude"])[1], "mean_signed_reaction_pct": g["announcement_day_return_pct_t0"].mean(),
                             "n": len(g)} for o, g in df.groupby("outcome")])
    by_year = df.groupby(["year", "outcome"])["magnitude"].mean().unstack()
    save_table(overall, "h6_reaction_by_outcome")
    save_table(by_year.reset_index(), "h6_reaction_by_year")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [0.6, 1.4]})
    ax = axes[0]
    colors = {"Beat": C_T3, "Miss": C_NEG}
    ax.bar(overall["outcome"], overall["mean_abs_reaction_pct"], color=[colors[o] for o in overall["outcome"]], width=0.55)
    ax.errorbar(overall["outcome"], overall["mean_abs_reaction_pct"], yerr=overall["ci95_pct"], fmt="none",
                ecolor=INK, capsize=3, lw=1)
    for i, v in enumerate(overall["mean_abs_reaction_pct"]):
        ax.text(i, v + 0.12, f"{v:.2f}%", ha="center", fontsize=9, color=INK2)
    ax.set_ylabel("Mean |announcement-day return| (%)")
    ax.set_title("H6: Reaction Size", loc="left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    for o in ("Beat", "Miss"):
        ax.plot(by_year.index, by_year[o], color=colors[o], marker="o", ms=5, label=o,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.set_xticks(by_year.index)
    ax.set_title("Mean Reaction Size by Year", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig21_h6_asymmetry", "H6: absolute announcement-day price reaction after beats and misses (95% CI), overall and by year.")


def fig_h5_regime_drift(pead: pd.DataFrame, regime_events: pd.DataFrame) -> None:
    df = pead.merge(regime_events[["ticker", "earnings_date", "eps_surprise_pct", "favorable_regime_t0"]],
                    on=["ticker", "earnings_date"], how="left").dropna(subset=["eps_surprise_pct"])
    lo, hi = df["eps_surprise_pct"].quantile([0.01, 0.99])
    df["sue"] = df["eps_surprise_pct"].clip(lo, hi)
    df["regime"] = np.where(df["favorable_regime_t0"], "Favorable", "Risk-off")
    df["sue_bin"] = pd.qcut(df["sue"], 10, labels=False, duplicates="drop") + 1
    binned = df.groupby(["regime", "sue_bin"]).agg(sue_mid=("sue", "median"), ret=("net_return_pct", "mean"),
                                                    n=("net_return_pct", "size")).reset_index()
    binned["ret_pct"] = binned["ret"] * 100
    save_table(binned, "h5_drift_by_surprise_decile_and_regime")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for reg, color in (("Favorable", C_T3), ("Risk-off", C_NEG)):
        d = binned[binned["regime"] == reg]
        ax.plot(d["sue_bin"], d["ret_pct"], color=color, marker="o", ms=6, label=reg,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(1, int(binned["sue_bin"].max()) + 1))
    ax.set_xlabel("EPS surprise decile (1 = largest miss, 10 = largest beat)")
    ax.set_ylabel("Mean PEAD net return per trade (%)")
    ax.set_title("H5: Post-Earnings Drift by Surprise Decile and Macro Regime", loc="left")
    ax.legend(loc="upper left")
    save(fig, "fig22_h5_regime_drift", "H5: mean PEAD return by EPS surprise decile in favorable and risk-off regimes.")


def fig_regime_narrowing(trades: dict[str, pd.DataFrame]) -> None:
    rows = []
    for name in ("T-3", "T+0"):
        t = trades[name]
        for label, subset in (("All events (regime-blind)", t), ("Favorable regime only", t[t["favorable_regime"] == True]),  # noqa: E712
                              ("Risk-off regime only", t[t["favorable_regime"] == False])):  # noqa: E712
            m, ci = mean_ci(subset["net_return_pct"] * 100)
            me, cie = mean_ci(subset["excess_return_pct"] * 100)
            rows.append({"signal": name, "subset": label, "mean_pct": m, "ci95_pct": ci,
                         "excess_mean_pct": me, "excess_ci95_pct": cie, "n": len(subset)})
    df = pd.DataFrame(rows)
    save_table(df, "regime_blind_vs_narrowed")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    subsets = df["subset"].unique()
    shade = {subsets[0]: "#8c8b86", subsets[1]: C_T3, subsets[2]: C_NEG}
    for ax, (col, cicol, title) in zip(axes, (("mean_pct", "ci95_pct", "Raw"),
                                              ("excess_mean_pct", "excess_ci95_pct", "Excess over market"))):
        x = np.arange(2)
        for i, s in enumerate(subsets):
            d = df[df["subset"] == s].set_index("signal").loc[["T-3", "T+0"]]
            pos = x + (i - 1) * 0.27
            ax.bar(pos, d[col], width=0.25, color=shade[s], label=s)
            ax.errorbar(pos, d[col], yerr=d[cicol], fmt="none", ecolor=INK, capsize=3, lw=1)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(["T-3", "T+0"])
        ax.set_title(f"{title} Return per Trade", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Average net return per trade (%)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.05, -0.1), ncol=3)
    save(fig, "fig23_regime_narrowing", "Return per trade for all events versus trades in favorable or risk-off regimes (95% CI).")


def capital_deployed(t: pd.DataFrame, calendar: pd.DatetimeIndex, start, end) -> pd.Series:
    """Daily sum of position sizes of open trades (share of capital invested) for the sized portfolio."""
    s = build_daily_capital_deployed(t, calendar)
    return s[(s.index >= start) & (s.index <= end)]


def fig_performance_summary(trades: dict[str, pd.DataFrame], preds: dict[str, pd.DataFrame],
                            calendar: pd.DatetimeIndex) -> None:
    """One summary of every headline metric: per-trade, annualized (both portfolio constructions), AUC."""
    open_p = pd.read_csv(TABLES / "portfolio_performance_open_trades.csv").set_index("series")
    sized = pd.read_csv(TABLES / "h3_sized_portfolio_performance.csv").set_index("series")
    start, end = trades["T-3"]["entry_date"].min(), trades["T-3"]["exit_date"].max()
    rows = []
    for name in ("T-3", "T+0", "Blend", "PEAD", "Market"):
        t = trades.get(name)
        row = {"strategy": name}
        if t is not None:
            row.update({"trades": len(t), "avg_net_return_per_trade_pct": 100 * t["net_return_pct"].mean(),
                        "usd_per_10k_trade": 10_000 * t["net_return_pct"].mean(),
                        "hit_rate_pct": 100 * (t["net_return_pct"] > 0).mean()})
        if name in preds:
            p = preds[name]
            row["auc"] = roc_auc_score(p["label"], p["predicted_proba"])
        if name in open_p.index:
            o = open_p.loc[name]
            row.update({"open_trade_annualized_return_pct": o["annualized_return_pct"],
                        "open_trade_sharpe": o["sharpe"], "open_trade_max_drawdown_pct": o["max_drawdown_pct"],
                        "open_trade_final_value_of_100k_usd": 100_000 * (1 + o["total_return_pct"] / 100)})
        if name in sized.index:
            s = sized.loc[name]
            row.update({"sized_annualized_return_pct": s["annualized_return_pct"],
                        "sized_annualized_vol_pct": s["annualized_vol_pct"], "sized_sharpe": s["sharpe"],
                        "sized_max_drawdown_pct": s["max_drawdown_pct"]})
        if name in ("T-3", "T+0"):
            c = capital_deployed(trades[name], calendar, start, end)
            row.update({"sized_avg_capital_deployed_pct": 100 * c.mean(), "sized_max_capital_deployed_pct": 100 * c.max()})
        rows.append(row)
    df = pd.DataFrame(rows)
    save_table(df, "performance_summary")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    panels = [
        ("Annualized Return (%)", "open_trade_annualized_return_pct", "sized_annualized_return_pct", "{:.1f}%"),
        ("Sharpe Ratio", "open_trade_sharpe", "sized_sharpe", "{:.2f}"),
        ("Maximum Drawdown (%)", "open_trade_max_drawdown_pct", "sized_max_drawdown_pct", "{:.1f}%"),
    ]
    names = ["T-3", "T+0", "Blend", "PEAD", "Market"]
    x = np.arange(len(names))
    for ax, (title, c_open, c_sized, fmt) in zip(axes, panels):
        d = df.set_index("strategy").reindex(names)
        for i, (col, label, alpha) in enumerate(((c_open, "Fully invested in open trades", 1.0),
                                                 (c_sized, "Confidence-sized (2% cap per trade)", 0.55))):
            vals = d[col]
            pos = x + (i - 0.5) * 0.38
            ax.bar(pos, vals, width=0.36, color=[SIGNAL_COLORS[n] for n in names], alpha=alpha,
                   edgecolor=SURFACE, linewidth=1, label=label)
            for xp, v in zip(pos, vals):
                if pd.notna(v):
                    ax.text(xp, v + (0.01 * abs(ax.get_ylim()[1]) if v >= 0 else -0.01 * abs(ax.get_ylim()[1])),
                            fmt.format(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK2)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=INK2, alpha=1.0, label="Fully invested in open trades (solid)"),
                        Patch(fc=INK2, alpha=0.55, label="Confidence-sized, 2% cap per trade (light)")],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Portfolio Performance 2018-2025, After Costs", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig29_performance_summary",
         f"Annualized return, Sharpe ratio and maximum drawdown for each strategy under two portfolio constructions "
         f"(fully invested across open trades; confidence-sized with a 2% cap per trade), 2018-2025, after costs. "
         f"Market = {MARKET_NAME}.")


def fig_hypoproject_summary() -> None:
    path = HYP / "summary.csv"
    if not path.exists():
        print(f"  (skipped fig24: {path} not found)")
        return
    s = pd.read_csv(path)
    s["label"] = s["hypoproject"] + "  " + s["subtest"].str.replace("sector_", "").str.replace("_", " ")
    s["q_plot"] = s["q_value"].clip(lower=1e-4)
    s = s.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    colors = np.where(s["q_value"] < 0.05, C_T3, C_MARKET)
    ax.scatter(s["q_plot"], s.index, c=colors, s=55, zorder=3, edgecolors=SURFACE, linewidths=1.2)
    ax.axvline(0.05, color=C_NEG, lw=1.2, ls="--")
    ax.text(0.052, len(s) - 0.6, "q = 0.05", color=C_NEG, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_yticks(s.index)
    ax.set_yticklabels(s["label"], fontsize=8)
    ax.set_xlabel("BH-adjusted q-value (log scale; values below 0.0001 shown at 0.0001)")
    ax.set_title(f"Hypoproject Tests (BH-corrected, {len(s)} sub-tests)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig24_hypoproject_summary", "BH-adjusted q-values of all hypoproject sub-tests (one correction across the whole family); blue = significant at q < 0.05.")

    tbl = pd.read_csv(path)
    tbl["p_value_fmt"] = tbl["p_value"].apply(lambda v: "< 0.0001" if v < 1e-4 else f"{v:.4f}")
    tbl["q_value_fmt"] = tbl["q_value"].apply(lambda v: "< 0.0001" if v < 1e-4 else f"{v:.4f}")
    save_table(tbl, "hypoproject_summary_formatted")


# --------------------------------------------------------------------------------------

def main(use_spy: bool) -> None:
    global MARKET_NAME, DAILY_RF
    MARKET_NAME = "SPY" if use_spy else "equal-weight universe"
    print("Loading data...")
    prices = pd.read_parquet(RAW / "prices.parquet")
    macro = pd.read_csv(RAW / "macro.csv", parse_dates=["date"])
    events = pd.read_parquet(PROCESSED / "events.parquet")
    regime_events = pd.read_parquet(PROCESSED / "regime_tagged_events.parquet")
    features = pd.read_parquet(PROCESSED / "features.parquet")
    selected = json.loads((PROCESSED / "selected_features.json").read_text())
    calendar = build_trading_calendar(prices)
    DAILY_RF = load_daily_risk_free_rate(RAW / "risk_free.csv", calendar)
    level = market_index(prices, use_spy)

    preds = {"T-3": pd.read_parquet(PROCESSED / "predictions_t3.parquet").dropna(subset=["label"]),
             "T+0": pd.read_parquet(PROCESSED / "predictions_t0.parquet").dropna(subset=["label"])}
    trades = {"T-3": pd.read_parquet(PROCESSED / "trades_t3.parquet"),
              "T+0": pd.read_parquet(PROCESSED / "trades_t0.parquet"),
              "PEAD": pd.read_parquet(PROCESSED / "pead_trades.parquet")}
    t3_pre = pre_announcement_t3(trades["T-3"], events, prices, calendar)

    def add_market(t: pd.DataFrame) -> pd.DataFrame:
        sign = np.where(t["direction"] == "long", 1.0, -1.0)
        mkt = market_return(level, t["entry_date"], t["exit_date"])
        return t.assign(market_move=sign * mkt, excess_return_pct=t["net_return_pct"].to_numpy() - sign * mkt)

    trades = {k: add_market(v) for k, v in trades.items()}
    t3_pre = add_market(t3_pre)
    sectors = events[["ticker", "gics_sector"]].drop_duplicates("ticker")

    print("Diagrams:")
    fig_conceptual_framework()
    fig_pipeline()
    fig_walk_forward(events)
    print("Sample and data:")
    fig_sample(events)
    fig_surprises(events)
    fig_regime_timeline(macro, regime_events)
    print("Model performance:")
    fig_auc(preds)
    fig_timing_vs_selection(preds)
    fig_auc_vs_literature(preds)
    table_classification_metrics()
    print("Returns:")
    fig_return_vs_market(trades)
    curves = fig_equity_curves(trades, prices, calendar, level)
    fig_t3_dollars(trades, curves)
    fig_pre_vs_post(trades, curves)
    fig_return_distribution(trades)
    fig_exit_reasons(trades)
    fig_long_short(trades)
    fig_t3_pre_announcement(trades["T-3"], t3_pre)
    print("Hypotheses:")
    fig_h3_sharpe(trades, prices, calendar)
    fig_h4_shap()
    fig_h4_correlation(features, selected)
    fig_sector_breadth(trades, sectors)
    fig_h6_asymmetry(events, features)
    fig_h5_regime_drift(trades["PEAD"], regime_events)
    fig_regime_narrowing(trades)
    fig_hypoproject_summary()
    fig_performance_summary(trades, preds, calendar)

    pd.DataFrame(_index).to_csv(OUT / "figure_index.csv", index=False)
    print(f"Done: {len(_index)} figures in {OUT}/ (captions in figure_index.csv)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spy", action="store_true", help="use SPY (yfinance) instead of the equal-weight proxy")
    main(parser.parse_args().spy)
