import pandas as pd
from unittest.mock import Mock

from src.ingestion.earnings import (
    drop_duplicate_earnings_keys,
    fetch_all_earnings,
    fetch_ticker_earnings,
    save_earnings,
)

_COLUMNS = ["ticker", "earnings_date", "eps_estimate", "eps_actual", "eps_surprise_pct", "before_open"]


def _fake_ticker(raw_df):
    fake = Mock()
    fake.get_earnings_dates = Mock(return_value=raw_df)
    return fake


def test_fetch_ticker_earnings_renames_and_flags_before_open():
    idx = pd.DatetimeIndex([
        "2024-08-01 16:00:00",  # after close
        "2024-01-25 07:30:00",  # before open
    ]).tz_localize("America/New_York")
    idx.name = "Earnings Date"
    raw = pd.DataFrame({
        "EPS Estimate": [1.34, 2.10],
        "Reported EPS": [1.40, 2.18],
        "Surprise(%)": [4.36, 3.81],
    }, index=idx)

    result = fetch_ticker_earnings("AAPL", limit=50, ticker_factory=lambda t: _fake_ticker(raw))

    assert list(result.columns) == _COLUMNS
    assert result["ticker"].eq("AAPL").all()
    assert result.loc[0, "before_open"] == False
    assert result.loc[1, "before_open"] == True
    assert result["earnings_date"].dt.tz is None


def test_fetch_ticker_earnings_empty_result():
    result = fetch_ticker_earnings("ZZZZ", limit=50, ticker_factory=lambda t: _fake_ticker(pd.DataFrame()))
    assert result.empty
    assert list(result.columns) == _COLUMNS


def test_fetch_all_earnings_retries_then_gives_up(monkeypatch):
    call_count = {"n": 0}

    def flaky_factory(ticker):
        call_count["n"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr("src.ingestion.earnings.time.sleep", lambda s: None)

    result = fetch_all_earnings(
        ["BAD"], limit=50, delay_seconds=0, max_retries=2,
        retry_backoff_seconds=0, ticker_factory=flaky_factory,
    )

    assert call_count["n"] == 2
    assert result.empty
    assert list(result.columns) == _COLUMNS


def test_drop_duplicate_earnings_keys_removes_entire_ambiguous_group():
    # Mirrors a real pattern found in the full 500-ticker universe run: both
    # eps_estimate AND eps_actual differ between the two rows for the same
    # (ticker, earnings_date) — consistent with yfinance capturing GAAP vs.
    # adjusted (non-GAAP) EPS as separate calendar entries, with no column
    # to tell which is which. Since there's no principled way to pick one,
    # the whole ambiguous group must be dropped — not resolved via keep="first".
    df = pd.DataFrame({
        "ticker": ["BAX", "BAX", "AAPL"],
        "earnings_date": pd.to_datetime(["2020-03-17", "2020-03-17", "2024-08-01"]),
        "eps_estimate": [0.88, 0.84, 1.34],
        "eps_actual": [0.97, 0.79, 1.40],
        "eps_surprise_pct": [10.00, -6.02, 4.36],
        "before_open": [True, True, False],
    })

    result = drop_duplicate_earnings_keys(df)

    assert list(result["ticker"]) == ["AAPL"]
    assert result["earnings_date"].iloc[0] == pd.Timestamp("2024-08-01")


def test_drop_duplicate_earnings_keys_drops_all_rows_in_a_larger_group():
    # A 4-row duplicate group (mirrors SMCI's real 2019-12-19 cluster) must
    # lose all 4 rows, not be reduced to 1.
    df = pd.DataFrame({
        "ticker": ["SMCI"] * 4 + ["MSFT"],
        "earnings_date": pd.to_datetime(["2019-12-19"] * 4 + ["2024-01-30"]),
        "eps_estimate": [0.06, 0.05, 0.06, 0.07, 2.90],
        "eps_actual": [0.05, 0.03, 0.04, 0.05, 2.93],
        "eps_surprise_pct": [-9.58, -43.40, -26.57, -32.49, 1.03],
        "before_open": [False, False, False, False, True],
    })

    result = drop_duplicate_earnings_keys(df)

    assert list(result["ticker"]) == ["MSFT"]


def test_drop_duplicate_earnings_keys_keeps_frame_unchanged_when_no_duplicates():
    df = pd.DataFrame({
        "ticker": ["AAPL", "MSFT"],
        "earnings_date": pd.to_datetime(["2024-08-01", "2024-01-30"]),
        "eps_estimate": [1.34, 2.90], "eps_actual": [1.40, 2.93],
        "eps_surprise_pct": [4.36, 1.03], "before_open": [False, True],
    })

    result = drop_duplicate_earnings_keys(df)

    pd.testing.assert_frame_equal(result.reset_index(drop=True), df.reset_index(drop=True))


def test_fetch_all_earnings_applies_duplicate_drop_automatically(monkeypatch):
    monkeypatch.setattr("src.ingestion.earnings.time.sleep", lambda s: None)

    def dupe_factory(ticker):
        idx = pd.DatetimeIndex(["2020-03-17 16:00:00", "2020-03-17 16:00:00"]).tz_localize("America/New_York")
        idx.name = "Earnings Date"
        raw = pd.DataFrame({
            "EPS Estimate": [0.88, 0.84], "Reported EPS": [0.97, 0.79], "Surprise(%)": [10.00, -6.02],
        }, index=idx)
        return _fake_ticker(raw)

    result = fetch_all_earnings(["BAX"], limit=50, delay_seconds=0, max_retries=1, retry_backoff_seconds=0, ticker_factory=dupe_factory)

    assert result.empty


def test_save_earnings_writes_parquet(tmp_path):
    df = pd.DataFrame({
        "ticker": ["AAPL"],
        "earnings_date": pd.to_datetime(["2024-08-01"]),
        "eps_estimate": [1.34], "eps_actual": [1.40], "eps_surprise_pct": [4.36],
        "before_open": [False],
    })
    out_path = tmp_path / "nested" / "earnings.parquet"

    save_earnings(df, out_path)

    loaded = pd.read_parquet(out_path)
    pd.testing.assert_frame_equal(loaded, df)
