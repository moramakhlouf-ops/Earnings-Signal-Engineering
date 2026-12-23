import pandas as pd

from src.ingestion.risk_free import daily_risk_free_rate, fetch_risk_free


def test_fetch_risk_free_returns_date_and_rate_columns_from_the_injected_history():
    index = pd.DatetimeIndex(["2020-01-02", "2020-01-03"], tz="America/New_York")
    history = lambda: pd.DataFrame({"Close": [1.5, None]}, index=index)  # noqa: E731

    result = fetch_risk_free("2020-01-01", "2020-01-31", history=history)

    assert result["date"].tolist() == [pd.Timestamp("2020-01-02")]
    assert result["rate_pct"].tolist() == [1.5]


def test_daily_risk_free_rate_compounds_the_annual_yield_and_carries_it_forward():
    rates = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "rate_pct": [2.52]})
    calendar = pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-03"]))

    result = daily_risk_free_rate(rates, calendar)

    expected = (1.0252) ** (1 / 252) - 1
    assert abs(result.iloc[0] - expected) < 1e-12
    assert abs(result.iloc[1] - expected) < 1e-12
