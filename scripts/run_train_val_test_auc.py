"""Training / validation / test AUC per walk-forward fold, for both signals.

Re-runs exactly the Stage 5 procedure (same folds, outer and inner embargo, 80/20 inner
chronological split, 24-config grid, random_state) and records, for every fold:
  - validation AUC: the winning configuration's AUC on the inner validation set,
  - training AUC:   the refit model's AUC on its own (embargoed) training window,
  - test AUC:       the refit model's AUC on the unseen test year.
It also confirms the test predictions are identical to data/processed/predictions_*.parquet,
so the numbers describe the same models used throughout the project. Nothing else is
overwritten.

Usage:
    python scripts/run_train_val_test_auc.py
Writes reports/model_training/train_val_test_auc.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from scripts.run_model_training import _HORIZONS, _build_horizon_table
from src.config import load_config
from src.models.folds import apply_embargo, generate_annual_folds, split_fold
from src.models.search import expand_grid, select_best_config
from src.models.targets import resolve_entry_dates
from src.regime.calendar import build_trading_calendar


def main() -> None:
    cfg = load_config("config/model_search_space.yaml")
    models_cfg = load_config("config/models.yaml")
    regime_cfg = load_config("config/regime.yaml")
    processed, raw = Path(cfg["paths"]["processed_dir"]), Path(cfg["paths"]["raw_dir"])
    out_dir = Path("reports/model_training")
    out_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(processed / "features.parquet")
    events = pd.read_parquet(processed / "regime_tagged_events.parquet")
    prices = pd.read_parquet(raw / "prices.parquet")
    selected = json.loads((processed / "selected_features.json").read_text(encoding="utf-8"))
    calendar = build_trading_calendar(prices)
    events = resolve_entry_dates(events, calendar,
                                 t_minus_offset_days=regime_cfg["hmm"]["t_minus_offset_days"])
    folds = generate_annual_folds(cfg["fold_scheme"]["first_test_year"], cfg["fold_scheme"]["last_test_year"])
    grid = expand_grid(cfg["xgboost_grid"])
    rs = cfg["random_state"]

    rows = []
    for horizon in _HORIZONS:
        cols = selected[horizon]
        table = _build_horizon_table(horizon, features, events, prices, calendar,
                                     models_cfg["target"]["holding_period_days"], cols)
        saved = pd.read_parquet(processed / f"predictions_{horizon}.parquet")
        for fold in folds:
            train_c, test = split_fold(table, "entry_date", fold)
            train = apply_embargo(train_c, "exit_date", fold.test_start)
            train, test = train[train["label"].notna()], test[test["label"].notna()]
            best, val_auc = select_best_config(train, cols, "label", "entry_date", "exit_date",
                                               cfg["fold_scheme"]["inner_train_fraction"], grid, rs)
            model = XGBClassifier(**best, random_state=rs).fit(train[cols], train["label"])
            train_auc = roc_auc_score(train["label"], model.predict_proba(train[cols])[:, 1])
            proba = model.predict_proba(test[cols])[:, 1]
            test_auc = roc_auc_score(test["label"], proba)
            ref = saved[saved["test_year"] == fold.test_year]["predicted_proba"].values
            identical = len(ref) == len(proba) and np.allclose(ref, proba, atol=1e-6)
            rows.append({"signal": "T-3" if horizon == "t3" else "T+0", "test_year": fold.test_year,
                         "train_events": len(train), "test_events": len(test),
                         "train_auc": train_auc, "validation_auc": val_auc, "test_auc": test_auc,
                         "matches_saved_predictions": identical, **{f"hp_{k}": v for k, v in best.items()}})
            print(f"{horizon} {fold.test_year}: train {train_auc:.4f} val {val_auc:.4f} test {test_auc:.4f} "
                  f"identical={identical}", flush=True)

    df = pd.DataFrame(rows)
    df.round(4).to_csv(out_dir / "train_val_test_auc.csv", index=False)
    summary = df.groupby("signal")[["train_auc", "validation_auc", "test_auc"]].agg(["mean", "std"]).round(4)
    print(summary)


if __name__ == "__main__":
    main()
