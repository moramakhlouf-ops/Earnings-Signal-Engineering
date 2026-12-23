"""Figure 30: strategy returns in the two market-stress years of the test period, the
2020 COVID-19 crash and the 2022 bear market (highlighted), versus the equal-weight market
and SPY. Calendar-year returns of the fully invested open-trade portfolios, after costs.

Inputs: reports/figures/tables/annual_returns.csv (equal-weight market run) and
reports/figures/tables/annual_returns_spy.csv (same run with --spy).

Usage:
    python scripts/make_stress_figure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TABLES = Path("reports/figures/tables")
OUT = Path("reports/figures")
C_T3, C_T0, C_PEAD, C_MARKET, C_SPY = "#2a78d6", "#eb6834", "#1baf7a", "#8c8b86", "#52514e"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

YEARS = [2020, 2022]


def main() -> None:
    ew = pd.read_csv(TABLES / "annual_returns.csv").set_index("year")
    spy = pd.read_csv(TABLES / "annual_returns_spy.csv").set_index("year")
    table = pd.DataFrame({
        "T-3": ew.loc[YEARS, "T-3"], "T+0": ew.loc[YEARS, "T+0"], "PEAD": ew.loc[YEARS, "PEAD"],
        "Equal-weight market": ew.loc[YEARS, "Market"], "SPY": spy.loc[YEARS, "Market"],
    })
    table.round(4).reset_index().to_csv(TABLES / "stress_year_returns.csv", index=False)

    series = [("T-3", C_T3), ("T+0", C_T0), ("PEAD", C_PEAD),
              ("Equal-weight market", C_MARKET), ("SPY", C_SPY)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width, x = 0.16, np.arange(len(YEARS))
    ax.axvspan(0.5, 1.5, color="#fde9e7", zorder=0)
    for k, (name, color) in enumerate(series):
        vals = table[name].values
        pos = x + (k - 2) * width
        bars = ax.bar(pos, vals, width * 0.92, color=color, label=name, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (1.2 if v >= 0 else -1.2),
                    f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8,
                    color=INK, fontweight="bold" if name == "T-3" else "normal")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, ["2020: COVID-19 crash", "2022: bear market"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Calendar-year return, after costs (%)")
    ax.set_title("Strategy Returns in Market-Stress Years", loc="left")
    t3, s = table.loc[2022, "T-3"], table.loc[2022, "SPY"]
    ax.annotate(f"2022: T-3 {t3:+.1f}% while SPY {s:+.1f}%", xy=(1 - 2 * width, t3),
                xytext=(0.62, 38), fontsize=9, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    lo = min(table.min().min(), 0) - 6
    ax.set_ylim(lo, table.max().max() + 10)
    fig.savefig(OUT / "fig30_stress_years.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    idx = OUT / "figure_index.csv"
    fi = pd.read_csv(idx)
    fi = fi[fi["figure"] != "fig30_stress_years.png"]
    fi.loc[len(fi)] = ["fig30_stress_years.png",
                       "Calendar-year returns of the fully invested T-3, T+0 and PEAD portfolios in the "
                       "2020 COVID-19 crash and the 2022 bear market (highlighted), versus the equal-weight "
                       "market and SPY, after costs."]
    fi.to_csv(idx, index=False)
    print(table.round(2))


if __name__ == "__main__":
    main()
