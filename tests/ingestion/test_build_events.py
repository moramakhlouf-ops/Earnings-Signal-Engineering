import logging

import pandas as pd

from src.ingestion.build_events import build_events, save_events


def _sample_earnings():
    return pd.DataFrame({
        "ticker": ["AAPL", "AAPL", "MSFT", "ZZZZ"],
        "earnings_date": pd.to_datetime(["2020-01-15", "2010-01-15", "2020-02-01", "2020-03-01"]),
        "eps_estimate": [1.0, 0.9, 2.0, 3.0],
        "eps_actual": [1.1, 0.95, 2.1, 3.1],
        "eps_surprise_pct": [10.0, 5.5, 5.0, 3.3],
        "before_open": [False, False, True, True],
    })


def _sample_universe():
    return pd.DataFrame({
        "ticker": ["AAPL", "MSFT"],
        "company_name": ["Apple Inc.", "Microsoft Corp."],
        "gics_sector": ["Information Technology", "Information Technology"],
    })


def test_build_events_filters_window_and_out_of_universe():
    result = build_events(_sample_earnings(), _sample_universe(), start="2015-01-01", end="2025-12-31")

    assert set(result["ticker"]) == {"AAPL", "MSFT"}
    assert len(result) == 2  # AAPL/2010 excluded by window, ZZZZ excluded (not in universe)
    assert (result["gics_sector"] == "Information Technology").all()


def test_build_events_drops_duplicate_ticker_date_pairs():
    earnings = pd.concat([_sample_earnings(), _sample_earnings().iloc[[0]]], ignore_index=True)

    result = build_events(earnings, _sample_universe(), start="2015-01-01", end="2025-12-31")

    assert len(result[result["ticker"] == "AAPL"]) == 1


def test_build_events_logs_drop_reasons_separately(caplog):
    """Duplicate drops must not be reported as out-of-universe drops."""
    # 5 rows: 1 out-of-universe (ZZZZ), 1 duplicate (AAPL/2020-01-15 twice),
    # 1 out-of-window (AAPL/2010) -> 2 events remain.
    earnings = pd.concat([_sample_earnings(), _sample_earnings().iloc[[0]]], ignore_index=True)

    with caplog.at_level(logging.INFO):
        result = build_events(earnings, _sample_universe(), start="2015-01-01", end="2025-12-31")

    assert len(result) == 2
    assert (
        "Built 2 events for 2 tickers "
        "(dropped 1 out-of-universe rows, 1 duplicate rows, 1 out-of-window rows)"
    ) in caplog.text


def test_save_events_writes_parquet(tmp_path):
    df = pd.DataFrame({
        "ticker": ["AAPL"],
        "earnings_date": pd.to_datetime(["2020-01-15"]),
        "eps_estimate": [1.0], "eps_actual": [1.1], "eps_surprise_pct": [10.0],
        "before_open": [False],
        "company_name": ["Apple Inc."], "gics_sector": ["Information Technology"],
    })
    out_path = tmp_path / "events.parquet"

    save_events(df, out_path)

    loaded = pd.read_parquet(out_path)
    pd.testing.assert_frame_equal(loaded, df)
