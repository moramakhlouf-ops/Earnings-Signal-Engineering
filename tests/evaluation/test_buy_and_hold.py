import pandas as pd

from src.evaluation.buy_and_hold import build_buy_and_hold_returns


def test_build_buy_and_hold_returns_is_the_equal_weighted_mean_across_tickers():
    # Verified by direct computation before writing this test:
    # AAA: 100 -> 110 (day2) -> 99 (day3): returns [NaN, 0.10, -0.10]
    # BBB: 50 -> 50 (day2) -> 55 (day3): returns [NaN, 0.00, 0.10]
    # Equal-weighted mean on day2: (0.10 + 0.00)/2 = 0.05
    # Equal-weighted mean on day3: (-0.10 + 0.10)/2 = 0.00
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    prices = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
        "date": list(dates) * 2,
        "close": [100.0, 110.0, 99.0, 50.0, 50.0, 55.0],
    })

    result = build_buy_and_hold_returns(prices, dates[0], dates[-1])

    assert abs(result[dates[1]] - 0.05) < 1e-9
    assert abs(result[dates[2]] - 0.00) < 1e-9
    assert dates[0] not in result.index  # first day has no prior close -> no return
