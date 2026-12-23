import pandas as pd

from src.models.folds import (
    apply_embargo,
    chronological_split,
    compute_exit_dates,
    generate_annual_folds,
    split_fold,
)


def test_generate_annual_folds_produces_expected_boundaries():
    folds = generate_annual_folds(first_test_year=2018, last_test_year=2020)

    assert [f.test_year for f in folds] == [2018, 2019, 2020]
    assert folds[0].test_start == pd.Timestamp("2018-01-01")
    assert folds[0].test_end == pd.Timestamp("2019-01-01")
    assert folds[2].test_start == pd.Timestamp("2020-01-01")
    assert folds[2].test_end == pd.Timestamp("2021-01-01")


def test_split_fold_separates_train_candidates_from_test_year():
    events = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "AAA", "AAA", "AAA"],
        "entry_date": pd.to_datetime([
            "2016-06-01", "2017-12-30", "2018-01-01", "2018-03-01", "2018-11-15", "2019-01-01",
        ]),
    })
    fold = generate_annual_folds(2018, 2018)[0]

    train_candidates, test = split_fold(events, "entry_date", fold)

    assert list(train_candidates["entry_date"]) == [pd.Timestamp("2016-06-01"), pd.Timestamp("2017-12-30")]
    # test_start (2018-01-01) is inclusive -> falls in test, not train_candidates.
    # test_end (2019-01-01) is exclusive -> falls in neither (it belongs to the next fold).
    assert list(test["entry_date"]) == [
        pd.Timestamp("2018-01-01"),
        pd.Timestamp("2018-03-01"),
        pd.Timestamp("2018-11-15"),
    ]
    assert pd.Timestamp("2018-01-01") not in set(train_candidates["entry_date"])
    assert pd.Timestamp("2019-01-01") not in set(train_candidates["entry_date"])
    assert pd.Timestamp("2019-01-01") not in set(test["entry_date"])


def test_apply_embargo_drops_rows_whose_exit_date_crosses_the_boundary():
    train_candidates = pd.DataFrame({
        "ticker": ["A", "B", "C", "D"],
        "exit_date": pd.to_datetime(["2017-12-15", "2017-12-31", "2018-01-01", "2018-01-02"]),
    })
    boundary = pd.Timestamp("2018-01-01")

    result = apply_embargo(train_candidates, "exit_date", boundary)

    # A's exit (Dec 15) and B's exit (Dec 31) are both before the boundary -> kept.
    # C's exit is exactly ON the boundary and D's exit (Jan 2) is after it -> both
    # are on/after the boundary, so their labels would encode test-period price
    # data, and both must be dropped. This pins down the >= (not >) drop rule at
    # the exact equality case, which is the highest-risk logic in the whole spec.
    assert list(result["ticker"]) == ["A", "B"]


def test_chronological_split_sorts_then_splits_positionally_regardless_of_input_order():
    # Deliberately out of chronological order, to prove the function sorts before
    # splitting rather than trusting input order.
    df = pd.DataFrame({
        "ticker": ["E", "A", "D", "B", "C"],
        "entry_date": pd.to_datetime(["2020-01-05", "2020-01-01", "2020-01-04", "2020-01-02", "2020-01-03"]),
    })

    inner_train, inner_val = chronological_split(df, "entry_date", train_fraction=0.6)

    assert list(inner_train["ticker"]) == ["A", "B", "C"]
    assert list(inner_val["ticker"]) == ["D", "E"]


def test_compute_exit_dates_shifts_by_holding_period_using_the_trading_calendar():
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=10))
    entry_dates = pd.Series([calendar[0], calendar[5], None])

    result = compute_exit_dates(entry_dates, calendar, holding_period_days=2)

    assert result.iloc[0] == calendar[2]
    assert result.iloc[1] == calendar[7]
    assert pd.isna(result.iloc[2])
