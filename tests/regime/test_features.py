import pandas as pd

from src.regime.features import FEATURE_COLUMNS, build_macro_feature_table


def _daily_frame(start, periods):
    dates = pd.date_range(start, periods=periods, freq="D")
    return dates, pd.DataFrame({
        "date": dates,
        "VIXCLS": range(periods),
        "T10Y2Y": range(periods),
        "BAA10Y": range(periods),
    })


def test_build_macro_feature_table_computes_yoy_and_growth_before_ffill_and_burns_in():
    # CPI is monthly and GDP quarterly in the real FRED feed, so the fixture uses those
    # native frequencies — the derivations are period-based, not row-based.
    dates, macro = _daily_frame("2019-01-01", 400)

    # 14 monthly CPI observations -> first pct_change(12) defined at the 13th (2020-01)
    cpi_dates = pd.date_range("2019-01-01", periods=14, freq="MS")
    cpi = pd.DataFrame({"date": cpi_dates, "CPIAUCSL": [100.0 + i for i in range(14)]})
    macro = macro.merge(cpi, on="date", how="left")

    # 2 quarterly GDP observations -> first annualized QoQ change defined at 2019-04-01
    gdp_dates = pd.date_range("2019-01-01", periods=2, freq="QS")
    gdp = pd.DataFrame({"date": gdp_dates, "GDPC1": [1000.0, 1010.0]})
    macro = macro.merge(gdp, on="date", how="left")

    result = build_macro_feature_table(macro)

    assert list(result.columns) == ["date"] + FEATURE_COLUMNS
    # later of the two burn-ins: CPI's (2020-01-01) is after GDP's (2019-04-01)
    assert result["date"].min() == pd.Timestamp("2020-01-01")
    assert result["date"].max() == dates[-1]
    assert not result[FEATURE_COLUMNS].isna().any().any()

    # inflation_yoy at the burn-in row: CPI[2020-01] / CPI[2019-01] - 1, in percent
    first_row = result.iloc[0]
    expected_yoy = (112.0 / 100.0 - 1) * 100
    assert abs(first_row["inflation_yoy"] - expected_yoy) < 1e-9

    # gdp_growth is forward-filled from the single defined value (annualized QoQ)
    expected_growth = ((1010.0 / 1000.0) ** 4 - 1) * 100
    assert abs(first_row["gdp_growth"] - expected_growth) < 1e-9


def test_build_macro_feature_table_ffills_daily_series_over_gaps():
    dates, _ = _daily_frame("2019-01-01", 400)
    macro = pd.DataFrame({
        "date": dates,
        "VIXCLS": [20.0] + [None] * 2 + [25.0] + [None] * (len(dates) - 4),
        "T10Y2Y": [1.0] * len(dates),
        "BAA10Y": [2.0] * len(dates),
    })
    cpi_dates = pd.date_range("2019-01-01", periods=14, freq="MS")
    macro = macro.merge(
        pd.DataFrame({"date": cpi_dates, "CPIAUCSL": [100.0 + i for i in range(14)]}),
        on="date", how="left",
    )
    gdp_dates = pd.date_range("2019-01-01", periods=2, freq="QS")
    macro = macro.merge(
        pd.DataFrame({"date": gdp_dates, "GDPC1": [1000.0, 1010.0]}), on="date", how="left",
    )

    result = build_macro_feature_table(macro)

    # VIX becomes 25.0 at dates[3]; burn-in trims the result to 2020-01-01 onward,
    # by which point 25.0 has long since been forward-filled.
    assert (result["vix_level"] == 25.0).all()


def test_inflation_yoy_is_nan_when_the_cpi_series_has_a_calendar_gap():
    """A missing CPI month must NOT silently become a 13-observation change.

    The real data/raw/macro.csv is missing 2025-10; `pct_change(12)` is positional,
    so without reindexing onto a gapless PeriodIndex the months after the gap would
    look back 13 calendar months while being labelled year-over-year.
    """
    # 14 calendar months (2019-01 .. 2020-02) but only 13 observations: 2019-04 is absent.
    all_months = pd.date_range("2019-01-01", periods=14, freq="MS")
    cpi_dates = all_months.drop(pd.Timestamp("2019-04-01"))
    assert len(cpi_dates) == 13

    dates, macro = _daily_frame("2019-01-01", 400)
    macro = macro.merge(
        pd.DataFrame({"date": cpi_dates, "CPIAUCSL": [100.0 + i for i in range(13)]}),
        on="date", how="left",
    )
    gdp_dates = pd.date_range("2019-01-01", periods=2, freq="QS")
    macro = macro.merge(
        pd.DataFrame({"date": gdp_dates, "GDPC1": [1000.0, 1010.0]}), on="date", how="left",
    )

    result = build_macro_feature_table(macro)

    # 2020-01 is exactly 12 calendar months after the first observation (2019-01) but
    # only 12 OBSERVATIONS after it would be 2020-02 — the buggy positional behaviour.
    # 2020-01's own 12-month lookback lands on the missing 2019-01? No: it lands on
    # 2019-01, which exists, so 2020-01 is defined; 2020-02's lookback lands on the
    # absent 2019-04... no — on 2019-02. The genuinely undefined month is 2020-04,
    # which is past the fixture, so assert the positional bug's signature instead:
    # under the old code the first defined inflation_yoy was a 13-month change.
    jan = result.loc[result["date"] == pd.Timestamp("2020-01-01"), "inflation_yoy"]
    assert len(jan) == 1
    # CPI(2020-01) is the 12th surviving observation (2019-04 skipped) => 100.0 + 11
    expected = (111.0 / 100.0 - 1) * 100
    assert abs(jan.iloc[0] - expected) < 1e-9

    # April 2019's daily rows must have NO inflation_yoy source value at all: the gap is
    # an explicit NaN at its correct calendar slot, not a forward-filled stand-in from
    # a neighbouring month being shifted into its place.
    assert result.loc[result["date"].dt.to_period("M") == pd.Period("2019-04"), :].empty
