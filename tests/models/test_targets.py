import numpy as np
import pandas as pd

from src.models.targets import compute_forward_return_labels, resolve_entry_dates
from src.regime.calendar import shift_trading_days


def _sample_calendar():
    return pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=40))


def _sample_prices():
    dates = _sample_calendar()
    # close rises steadily by 1.0/day for AAA, falls by 1.0/day for BBB —
    # makes the forward-return sign trivially predictable for a hand-checked test.
    return pd.concat([
        pd.DataFrame({"date": dates, "ticker": "AAA", "close": 100.0 + np.arange(len(dates))}),
        pd.DataFrame({"date": dates, "ticker": "BBB", "close": 100.0 - np.arange(len(dates))}),
    ], ignore_index=True)


def test_resolve_entry_dates_matches_stage3s_before_open_logic():
    calendar = _sample_calendar()
    events = pd.DataFrame({
        "ticker": ["AAA", "BBB"],
        "earnings_date": pd.to_datetime(["2020-01-10", "2020-01-10"]),
        "before_open": [True, False],
    })

    result = resolve_entry_dates(events, calendar, t_minus_offset_days=3)

    # 2020-01-10 is a Friday -> calendar index 7. T-3 -> index 4 -> 2020-01-07 (both rows).
    assert result.loc[0, "t3_entry_date"] == pd.Timestamp("2020-01-07")
    assert result.loc[1, "t3_entry_date"] == pd.Timestamp("2020-01-07")
    # before_open=True -> T0 = earnings_date itself (2020-01-10)
    assert result.loc[0, "t0_entry_date"] == pd.Timestamp("2020-01-10")
    # before_open=False -> T0 = next trading day (2020-01-13, Monday)
    assert result.loc[1, "t0_entry_date"] == pd.Timestamp("2020-01-13")


def _replicate_stage3_entry_dates(events: pd.DataFrame, calendar: pd.DatetimeIndex, t_minus_offset_days: int):
    """Independently reimplements src/features/build_features.py:45-53's inline
    date-derivation logic (T-3 and the T0 'reaction' day) -- written fresh HERE, not
    imported from build_features.py or from src.models.targets -- so the test below
    cross-checks resolve_entry_dates against Stage 3's real algorithm rather than
    comparing resolve_entry_dates against itself under a different name. If Stage 3's
    before_open branching logic ever changes, this replica must be updated too, and
    the two would need to be re-synchronized deliberately rather than silently
    drifting apart.
    """
    t3_dates, t0_dates = [], []
    for _, row in events.iterrows():
        t3_dates.append(shift_trading_days(row["earnings_date"], -t_minus_offset_days, calendar))
        if row["before_open"]:
            reaction = shift_trading_days(row["earnings_date"], 0, calendar)
        else:
            reaction = shift_trading_days(row["earnings_date"], 1, calendar)
        t0_dates.append(reaction)
    return pd.DataFrame({"t3_entry_date": t3_dates, "t0_entry_date": t0_dates})


def test_resolve_entry_dates_matches_independently_replicated_stage3_logic():
    # This is the same cross-check the final code reviewer ran manually against the
    # real 1100-row dataset, made permanent as a fast synthetic regression test:
    # resolve_entry_dates's output must match a SEPARATELY-written replica of Stage
    # 3's inline logic, not just hand-picked hardcoded dates (which the test above
    # already covers, but which can't catch Stage 3's own logic changing out from
    # under it). Covers before_open True/False, multiple tickers/dates sharing an
    # earnings_date, and a date early enough in the calendar that T-3 falls out of
    # range (None) for both implementations.
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=60))
    events = pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
        "earnings_date": pd.to_datetime([
            "2020-01-10", "2020-01-10", "2020-02-05", "2020-02-05", "2020-01-02", "2020-03-16",
        ]),
        "before_open": [True, False, True, False, False, True],
    })

    result = resolve_entry_dates(events, calendar, t_minus_offset_days=3)
    replica = _replicate_stage3_entry_dates(events, calendar, t_minus_offset_days=3)

    pd.testing.assert_series_equal(
        result["t3_entry_date"].reset_index(drop=True),
        replica["t3_entry_date"].reset_index(drop=True),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        result["t0_entry_date"].reset_index(drop=True),
        replica["t0_entry_date"].reset_index(drop=True),
        check_names=False,
    )
    # Sanity-check the fixture actually exercises the out-of-range None branch in
    # both implementations, not just in-range dates. (Assigning a Python None into a
    # datetime-dtype DataFrame column normalizes it to pandas' NaT -- both `result`
    # and `replica` go through this same normalization, so they're compared the
    # same way.)
    assert pd.isna(result.loc[4, "t3_entry_date"])
    assert pd.isna(replica.loc[4, "t3_entry_date"])


def test_compute_forward_return_labels_matches_hand_computed_values():
    calendar = _sample_calendar()
    prices = _sample_prices()
    # AAA entry at 2020-01-07 (index 4, close=104.0); +20 trading days -> index 24 (close=124.0)
    # BBB entry at 2020-01-07 (index 4, close=96.0); +20 trading days -> index 24 (close=76.0)
    tickers = pd.Series(["AAA", "BBB"])
    entry_dates = pd.Series(pd.to_datetime(["2020-01-07", "2020-01-07"]))

    result = compute_forward_return_labels(tickers, entry_dates, prices, calendar, holding_period_days=20)

    expected_aaa_return = (124.0 / 104.0 - 1) * 100
    expected_bbb_return = (76.0 / 96.0 - 1) * 100
    assert abs(result.loc[0, "forward_return_pct"] - expected_aaa_return) < 1e-9
    assert result.loc[0, "label"] == 1.0  # AAA rises -> positive forward return
    assert abs(result.loc[1, "forward_return_pct"] - expected_bbb_return) < 1e-9
    assert result.loc[1, "label"] == 0.0  # BBB falls -> non-positive forward return


def test_compute_forward_return_labels_nan_for_none_entry_date():
    calendar = _sample_calendar()
    prices = _sample_prices()

    result = compute_forward_return_labels(
        pd.Series(["AAA"]), pd.Series([None]), prices, calendar, holding_period_days=20,
    )

    assert pd.isna(result.loc[0, "forward_return_pct"])
    assert pd.isna(result.loc[0, "label"])


def test_compute_forward_return_labels_nan_when_exit_date_beyond_calendar():
    calendar = _sample_calendar()  # only 40 trading days
    prices = _sample_prices()
    # entry at the last calendar date -> +20 trading days is out of range -> None -> NaN
    entry_dates = pd.Series([calendar[-1]])

    result = compute_forward_return_labels(
        pd.Series(["AAA"]), entry_dates, prices, calendar, holding_period_days=20,
    )

    assert pd.isna(result.loc[0, "forward_return_pct"])
    assert pd.isna(result.loc[0, "label"])


def test_compute_forward_return_labels_nan_when_ticker_not_in_prices():
    calendar = _sample_calendar()
    prices = _sample_prices()
    # CCC ticker is not in prices at all -> NaN for both columns
    tickers = pd.Series(["CCC"])
    entry_dates = pd.Series(pd.to_datetime(["2020-01-07"]))

    result = compute_forward_return_labels(tickers, entry_dates, prices, calendar, holding_period_days=20)

    assert pd.isna(result.loc[0, "forward_return_pct"])
    assert pd.isna(result.loc[0, "label"])


def test_compute_forward_return_labels_nan_when_entry_date_missing_in_prices():
    calendar = _sample_calendar()
    dates = calendar
    # Create prices dataframe that has AAA but only for a subset of dates
    # Include indices 10-30, excluding index 4 (2020-01-07, our entry date)
    available_indices = list(range(10, 31))
    subset_dates = dates[available_indices]
    prices = pd.DataFrame({
        "date": subset_dates,
        "ticker": "AAA",
        "close": 100.0 + np.array(available_indices),
    })
    # Entry at 2020-01-07 (index 4) which is not in the prices data
    tickers = pd.Series(["AAA"])
    entry_dates = pd.Series(pd.to_datetime(["2020-01-07"]))

    result = compute_forward_return_labels(tickers, entry_dates, prices, calendar, holding_period_days=20)

    assert pd.isna(result.loc[0, "forward_return_pct"])
    assert pd.isna(result.loc[0, "label"])
