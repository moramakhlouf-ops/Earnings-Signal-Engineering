import logging

import numpy as np
import pandas as pd

from src.ingestion.prices import chunk_tickers, fetch_all_prices, fetch_price_batch, save_prices

_FIELDS = ["Open", "High", "Low", "Close", "Volume"]
_DATES = pd.to_datetime(["2024-01-02", "2024-01-03"])


def _raw_frame(tickers, nan_tickers=(), nan_dates=()):
    """Build a yfinance-shaped MultiIndex result.

    Tickers in `nan_tickers` come back all-NaN but still present in the column
    MultiIndex — yfinance's real failure mode for a throttled batch download.
    """
    columns = pd.MultiIndex.from_product([list(tickers), _FIELDS], names=["Ticker", "Price"])
    data = {}
    for ticker in tickers:
        for i, field in enumerate(_FIELDS):
            data[(ticker, field)] = [
                np.nan if (ticker in nan_tickers or str(date.date()) in nan_dates) else 100.0 + i
                for date in _DATES
            ]
    df = pd.DataFrame(data, index=_DATES, columns=columns)
    df.index.name = "Date"
    return df


def _fake_download(**kwargs):
    return _raw_frame(kwargs["tickers"])


def test_chunk_tickers_splits_into_batches():
    result = chunk_tickers(["A", "B", "C", "D", "E"], batch_size=2)
    assert result == [["A", "B"], ["C", "D"], ["E"]]


def test_fetch_price_batch_reshapes_to_long_form():
    result = fetch_price_batch(["AAPL", "MSFT"], "2024-01-01", "2024-01-05", downloader=_fake_download)

    assert list(result.columns) == ["date", "ticker", "open", "high", "low", "close", "volume"]
    assert set(result["ticker"]) == {"AAPL", "MSFT"}
    assert len(result) == 4  # 2 tickers x 2 dates


def test_fetch_price_batch_drops_all_nan_ticker(caplog):
    """yfinance returns a failed ticker as all-NaN columns that ARE present."""
    def downloader(**kwargs):
        return _raw_frame(kwargs["tickers"], nan_tickers={"MSFT"})

    with caplog.at_level(logging.WARNING):
        result = fetch_price_batch(["AAPL", "MSFT"], "2024-01-01", "2024-01-05", downloader=downloader)

    assert set(result["ticker"]) == {"AAPL"}
    assert len(result) == 2  # only AAPL's two dates
    assert result[["open", "high", "low", "close", "volume"]].notna().all().all()
    assert "MSFT" in caplog.text


def test_fetch_price_batch_drops_individual_all_nan_rows():
    def downloader(**kwargs):
        return _raw_frame(kwargs["tickers"], nan_dates={"2024-01-03"})

    result = fetch_price_batch(["AAPL"], "2024-01-01", "2024-01-05", downloader=downloader)

    assert len(result) == 1
    assert result["date"].tolist() == [pd.Timestamp("2024-01-02")]


def test_fetch_all_prices_retries_when_ticker_silently_missing():
    """An all-NaN ticker raises nothing, but must still engage the retry loop."""
    calls = {"n": 0}

    def flaky_downloader(**kwargs):
        calls["n"] += 1
        nan_tickers = {"MSFT"} if calls["n"] == 1 else set()
        return _raw_frame(kwargs["tickers"], nan_tickers=nan_tickers)

    result = fetch_all_prices(
        ["AAPL", "MSFT"], "2024-01-01", "2024-01-05", batch_size=2,
        retry_delay_seconds=0, max_retries=3, downloader=flaky_downloader,
    )

    assert calls["n"] == 2  # first attempt silently dropped MSFT, second succeeded
    assert set(result["ticker"]) == {"AAPL", "MSFT"}
    assert len(result) == 4


def test_fetch_all_prices_gives_up_on_batch_but_continues_run(caplog):
    """A permanently failing batch must not discard the other batches' data."""
    calls = {"n": 0}

    def downloader(**kwargs):
        calls["n"] += 1
        tickers = kwargs["tickers"]
        nan_tickers = {"BAD"} if "BAD" in tickers else set()
        return _raw_frame(tickers, nan_tickers=nan_tickers)

    with caplog.at_level(logging.ERROR):
        result = fetch_all_prices(
            ["BAD", "AAPL"], "2024-01-01", "2024-01-05", batch_size=1,
            retry_delay_seconds=0, max_retries=2, downloader=downloader,
        )

    assert calls["n"] == 3  # 2 failed attempts for BAD, 1 successful for AAPL
    assert set(result["ticker"]) == {"AAPL"}
    assert len(result) == 2
    assert "BAD" in caplog.text
    assert "permanently failed" in caplog.text


def test_fetch_all_prices_keeps_partial_batch_after_giving_up():
    """Tickers that did return data in a failing batch are still kept."""
    def downloader(**kwargs):
        return _raw_frame(kwargs["tickers"], nan_tickers={"BAD"})

    result = fetch_all_prices(
        ["AAPL", "BAD"], "2024-01-01", "2024-01-05", batch_size=2,
        retry_delay_seconds=0, max_retries=2, downloader=downloader,
    )

    assert set(result["ticker"]) == {"AAPL"}
    assert len(result) == 2


def test_fetch_all_prices_retries_raised_exception_then_continues(caplog):
    """A batch whose download raises every time is logged and skipped, not fatal."""
    calls = {"n": 0}

    def flaky_downloader(**kwargs):
        calls["n"] += 1
        if "AAPL" in kwargs["tickers"]:
            raise RuntimeError("rate limited")
        return _raw_frame(kwargs["tickers"])

    with caplog.at_level(logging.ERROR):
        result = fetch_all_prices(
            ["AAPL", "MSFT"], "2024-01-01", "2024-01-05", batch_size=1,
            retry_delay_seconds=0, max_retries=2, downloader=flaky_downloader,
        )

    assert calls["n"] == 3  # AAPL retried twice then given up, MSFT fetched once
    assert set(result["ticker"]) == {"MSFT"}
    assert "AAPL" in caplog.text


def test_fetch_all_prices_returns_empty_frame_when_everything_fails():
    def downloader(**kwargs):
        raise RuntimeError("rate limited")

    result = fetch_all_prices(
        ["AAPL"], "2024-01-01", "2024-01-05", batch_size=1,
        retry_delay_seconds=0, max_retries=2, downloader=downloader,
    )

    assert result.empty
    assert list(result.columns) == ["date", "ticker", "open", "high", "low", "close", "volume"]


def test_save_prices_writes_parquet(tmp_path):
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02"]),
        "ticker": ["AAPL"],
        "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5], "volume": [1000],
    })
    out_path = tmp_path / "nested" / "prices.parquet"

    save_prices(df, out_path)

    loaded = pd.read_parquet(out_path)
    pd.testing.assert_frame_equal(loaded, df)


def test_save_prices_warns_about_all_nan_rows(tmp_path, caplog):
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
        "ticker": ["AAPL", "AAPL"],
        "open": [100.0, np.nan], "high": [101.0, np.nan], "low": [99.0, np.nan],
        "close": [100.5, np.nan], "volume": [1000.0, np.nan],
    })

    with caplog.at_level(logging.WARNING):
        save_prices(df, tmp_path / "prices.parquet")

    assert "1 of 2 price rows have no OHLCV values" in caplog.text
