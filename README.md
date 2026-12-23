# Earnings Signal Engineering

**A dual-horizon machine learning framework for trading U.S. stocks around earnings announcements.**

Two walk-forward XGBoost models predict the direction of a stock's move around its
earnings release:

- **T-3 signal**: enters the trade 3 trading days *before* the announcement.
- **T+0 signal**: enters on the announcement reaction day, competing with classic
  post-earnings-announcement drift (PEAD).

Both models use three families of engineered features: **macro regime** (a Hidden Markov
Model regime, VIX, term and credit spreads, inflation, GDP growth), **earnings history**
(surprise mean and volatility, beat streak) and **technical** (momentum, SMA gaps, ATR,
RSI, volume). Every trade is backtested out of sample with ATR-based stops and targets and
transaction costs.

![Portfolio performance](reports/figures/fig29_performance_summary.png)

## Headline results (out of sample, 2018-2025, after costs)

| Strategy | Trades | Avg net return / trade | Annualized return | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| **T-3 (fully invested)** | 15,426 | 0.7467% | **18.74%** | 0.83 | -30.95% |
| **T-3 (confidence-sized, 2% cap)** | 15,426 | 0.7467% | 12.30% | **0.97** | **-11.57%** |
| T+0 (confidence-sized) | 15,417 | 0.7479% | 11.50% | 0.62 | -24.92% |
| Blend T-3 + T+0 (inverse-vol) | | | 12.10% | 0.83 | -16.69% |
| PEAD baseline | 15,400 | 0.5223% | 9.88% | 0.54 | -27.47% |
| Market (equal-weight universe) | | | 16.45% | 0.73 | -38.38% |

$100k traded on the T-3 signal grows to about **$392k**, against $336k for the market.
Out-of-sample AUC: T-3 0.5387, T+0 0.5475 (both significant, DeLong p < 0.0001).

## Research questions tested

All p-values are Benjamini-Hochberg FDR corrected together across 8 sub-tests; 7 are significant.

| # | Claim | Result |
|---|---|---|
| H1 | Trading *before* earnings (T-3) earns a significant positive net return | Supported (+0.7467%/trade) |
| H2 | Adding macro, earnings-history and technical features improves PEAD | Supported (+0.2255%/trade, q = 0.0011) |
| H3 | Blending T-3 and T+0 beats either signal alone on Sharpe | Partially supported (beats T+0, not T-3) |
| H4 | Macro-regime features contribute most to predictive power (SHAP) | Supported |
| H5 | PEAD is stronger in stressed (HMM risk-off) regimes | Supported |
| H6 | Earnings misses move prices more than beats (the "torpedo" effect) | Supported |

## Pipeline

```
Ingestion -> HMM regime -> Features -> Feature selection -> Walk-forward XGBoost
          -> Backtest (ATR stops, costs, sizing) -> Evaluation (SHAP, AUC) -> Statistical tests
```

| Stage | Script | Output |
|---|---|---|
| 1. Ingestion | `scripts/run_ingestion.py` | `data/raw/` (Yahoo Finance, FRED, S&P 500 list) |
| 2. Regime | `scripts/run_regime.py` | `data/processed/regime_tagged_events.parquet` |
| 3. Features | `scripts/run_features.py` | `data/processed/features.parquet` |
| 4. Feature selection | `scripts/run_feature_selection.py` | `data/processed/selected_features.json` |
| 5. Model training | `scripts/run_model_training.py` | `data/processed/predictions_*.parquet` |
| 6. Backtest | `scripts/run_backtest.py` | `data/processed/trades_*.parquet` |
| 7. Evaluation | `scripts/run_evaluation.py` | `reports/evaluation/` |
| 8. Hypotheses | `scripts/run_hypotheses.py` | `reports/hypotheses/summary.csv` |
| Robustness | `scripts/run_robustness.py` | `reports/robustness/` |
| Figures | `scripts/run_figures.py` | `reports/figures/` (30 figures + tables) |

The processed outputs of stages 2-7 (`data/processed/`) and all results (`reports/`) are
included. Raw market data is **not** redistributed; run Stage 1 to download it.

## Project structure

```
config/     YAML configuration for every stage
src/        ingestion, regime, features, models, backtest, evaluation, hypotheses
scripts/    one entry point per pipeline stage
tests/      pytest unit tests
data/       processed datasets (raw data is downloaded by Stage 1)
reports/    evaluation metrics, statistical tests, robustness checks, figures
```

## Setup

Two Python environments are needed, because `hmmlearn` (Stage 2 only) has no Python 3.14 wheel.

```bash
# Main environment: Python 3.14
python -m pip install -r requirements.txt

# Regime environment: Python 3.12 (Stage 2 only)
py -3.12 -m venv .venv312
.venv312\Scripts\python -m pip install -r requirements-regime.txt
```

Run the full pipeline from the project root:

```bash
python scripts/run_ingestion.py --config config/data.yaml
.venv312\Scripts\python scripts/run_regime.py --config config/regime.yaml
python scripts/run_features.py --config config/features.yaml
python scripts/run_feature_selection.py --config config/models.yaml
python scripts/run_model_training.py --config config/model_search_space.yaml
python scripts/run_backtest.py --config config/backtest.yaml
python scripts/run_evaluation.py --config config/evaluation.yaml
python scripts/run_hypotheses.py --config config/hypothesis_testing.yaml
python scripts/run_robustness.py
python scripts/run_figures.py
```

Ingestion downloads live data, so a fresh run uses a newer universe and observations and
gives slightly different numbers. Models, the bootstrap and the permutation tests use a fixed
`random_state = 42`.

## Tests

```bash
python -m pytest
```

## Tech stack

Python, pandas, NumPy, XGBoost, scikit-learn, SHAP, hmmlearn, statsmodels, SciPy,
matplotlib, yfinance, pytest.

## Author

Mora Makhlouf
