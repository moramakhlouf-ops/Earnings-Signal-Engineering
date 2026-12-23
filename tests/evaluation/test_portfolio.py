import numpy as np
import pandas as pd

from src.evaluation.portfolio import (
    add_cash_interest,
    build_daily_capital_deployed,
    build_daily_portfolio_returns,
    compute_economic_metrics,
    compute_sortino_ratio,
)


def _calendar():
    return pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))


def test_build_daily_portfolio_returns_computes_a_single_long_trades_daily_path():
    calendar = _calendar()
    trades = pd.DataFrame({
        "ticker": ["AAA"], "direction": ["long"],
        "entry_date": [calendar[0]], "exit_date": [calendar[2]],
        "entry_price": [100.0], "exit_price": [104.0],
        "position_size_pct": [0.02],
        "gross_return_pct": [0.04], "net_return_pct": [0.039],  # cost_fraction = 0.001
    })
    prices = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA"],
        "date": [calendar[0], calendar[1], calendar[2]],
        "close": [100.0, 102.0, 104.0],
    })

    result = build_daily_portfolio_returns(trades, prices, calendar)

    # Day 1 (calendar[1]): (102/100 - 1) * 0.02 = 0.0004
    assert abs(result[calendar[1]] - 0.0004) < 1e-9
    # Day 2 (exit, calendar[2]): ((104/102 - 1) - 0.001) * 0.02
    # = (0.0196078431... - 0.001) * 0.02 = 0.000372156...
    expected_day2 = ((104.0 / 102.0 - 1) - 0.001) * 0.02
    assert abs(result[calendar[2]] - expected_day2) < 1e-9


def test_build_daily_portfolio_returns_flips_sign_for_a_short_trade():
    calendar = _calendar()
    trades = pd.DataFrame({
        "ticker": ["BBB"], "direction": ["short"],
        "entry_date": [calendar[0]], "exit_date": [calendar[1]],
        "entry_price": [100.0], "exit_price": [94.0],
        "position_size_pct": [0.02],
        "gross_return_pct": [0.06], "net_return_pct": [0.059],
    })
    prices = pd.DataFrame({
        "ticker": ["BBB"], "date": [calendar[1]], "close": [94.0],
    })

    result = build_daily_portfolio_returns(trades, prices, calendar)

    # short: signed_return = -((94/100 - 1)) - cost = -(-0.06) - 0.001 = 0.059
    expected = (0.06 - 0.001) * 0.02
    assert abs(result[calendar[1]] - expected) < 1e-9


def test_build_daily_portfolio_returns_sums_multiple_open_trades_the_same_day():
    calendar = _calendar()
    trades = pd.DataFrame({
        "ticker": ["AAA", "CCC"], "direction": ["long", "long"],
        "entry_date": [calendar[0], calendar[0]], "exit_date": [calendar[1], calendar[1]],
        "entry_price": [100.0, 50.0], "exit_price": [101.0, 51.0],
        "position_size_pct": [0.02, 0.02],
        "gross_return_pct": [0.01, 0.02], "net_return_pct": [0.009, 0.019],
    })
    prices = pd.DataFrame({
        "ticker": ["AAA", "CCC"], "date": [calendar[1], calendar[1]], "close": [101.0, 51.0],
    })

    result = build_daily_portfolio_returns(trades, prices, calendar)

    aaa_contribution = (0.01 - 0.001) * 0.02
    ccc_contribution = (0.02 - 0.001) * 0.02
    assert abs(result[calendar[1]] - (aaa_contribution + ccc_contribution)) < 1e-9


def test_build_daily_portfolio_returns_fills_a_no_trades_open_gap_day_with_zero():
    calendar = _calendar()
    trades = pd.DataFrame({
        "ticker": ["AAA", "AAA"], "direction": ["long", "long"],
        "entry_date": [calendar[0], calendar[5]], "exit_date": [calendar[1], calendar[6]],
        "entry_price": [100.0, 100.0], "exit_price": [101.0, 101.0],
        "position_size_pct": [0.02, 0.02],
        "gross_return_pct": [0.01, 0.01], "net_return_pct": [0.009, 0.009],
    })
    prices = pd.DataFrame({
        "ticker": ["AAA"] * 2, "date": [calendar[1], calendar[6]], "close": [101.0, 101.0],
    })

    result = build_daily_portfolio_returns(trades, prices, calendar)

    # calendar[3] falls strictly between the two trades -- no position open that day.
    assert calendar[3] in result.index
    assert result[calendar[3]] == 0.0


def test_compute_economic_metrics_computes_max_drawdown_from_known_values():
    # Verified by direct computation before writing this test: equity path from
    # daily_returns [0.10, -0.20, 0.05] starting at 1.0 -> 1.10, 0.88, 0.924.
    # cummax: 1.10, 1.10, 1.10. drawdown: 0, 0.88/1.10-1=-0.20, 0.924/1.10-1=-0.16.
    # max_drawdown = -0.20 (day 2), an exact, clean value.
    daily_returns = pd.Series([0.10, -0.20, 0.05])
    trades = pd.DataFrame({"net_return_pct": [0.10, -0.20, 0.05]})

    result = compute_economic_metrics(daily_returns, trades)

    assert abs(result["max_drawdown"] - (-0.20)) < 1e-9


def test_compute_economic_metrics_hit_rate_and_mean_net_return():
    daily_returns = pd.Series([0.01, -0.01])
    trades = pd.DataFrame({"net_return_pct": [0.05, -0.02, 0.03, -0.01]})

    result = compute_economic_metrics(daily_returns, trades)

    # 2 of 4 trades are net-positive.
    assert abs(result["hit_rate"] - 0.5) < 1e-9
    assert abs(result["mean_net_return_pct"] - 0.0125) < 1e-9


def test_compute_economic_metrics_sharpe_ratio_matches_the_annualized_formula():
    # Sharpe = mean(daily_returns) / std(daily_returns, ddof=1) * sqrt(252), 0% risk-free
    # rate. Verified independently via numpy in this test (not copied from the
    # production formula string) to catch an implementation mismatch, not just confirm
    # self-consistency.
    import numpy as np

    daily_returns = pd.Series([0.02, -0.01, 0.03, -0.02])
    trades = pd.DataFrame({"net_return_pct": [0.01]})

    result = compute_economic_metrics(daily_returns, trades)

    expected_sharpe = (
        np.mean(daily_returns) / np.std(daily_returns, ddof=1) * (252 ** 0.5)
    )
    assert abs(result["sharpe_ratio"] - expected_sharpe) < 1e-6


def test_compute_economic_metrics_returns_nan_sharpe_when_std_is_zero():
    daily_returns = pd.Series([0.01, 0.01, 0.01])
    trades = pd.DataFrame({"net_return_pct": [0.01]})

    result = compute_economic_metrics(daily_returns, trades)

    assert pd.isna(result["sharpe_ratio"])


def test_compute_sortino_ratio_matches_the_annualized_downside_deviation_formula():
    # Sortino = mean(daily_returns) / sqrt(mean(min(r, 0)^2)) * sqrt(252), 0% MAR,
    # matching compute_economic_metrics' 0% risk-free Sharpe convention. Verified
    # independently via numpy in this test, not copied from the production formula.
    daily_returns = pd.Series([0.02, -0.01, 0.03, -0.02])

    result = compute_sortino_ratio(daily_returns)

    downside = np.clip(daily_returns.to_numpy(), a_min=None, a_max=0)
    expected_sortino = np.mean(daily_returns) / np.sqrt(np.mean(downside ** 2)) * (252 ** 0.5)
    assert abs(result - expected_sortino) < 1e-6


def test_compute_sortino_ratio_returns_nan_when_there_is_no_downside():
    daily_returns = pd.Series([0.01, 0.02, 0.015, 0.005])

    result = compute_sortino_ratio(daily_returns)

    assert pd.isna(result)


def test_compute_sortino_ratio_ignores_upside_volatility_that_sharpe_penalizes():
    # Shape a stop-loss-bounded strategy actually produces: small, tight losses (SL-
    # capped) and large, volatile wins (upside is never capped). Sharpe treats the
    # volatile wins as "risk"; Sortino, which only penalizes downside deviation,
    # should not -- so Sortino must come out higher than Sharpe on this series.
    rng = np.random.default_rng(0)
    n = 500
    small_losses = -np.abs(rng.normal(0.001, 0.0003, n))
    big_wins = rng.exponential(0.02, n)
    is_win = rng.random(n) > 0.5
    daily_returns = pd.Series(np.where(is_win, big_wins, small_losses))

    sortino = compute_sortino_ratio(daily_returns)
    trades = pd.DataFrame({"net_return_pct": pd.Series([], dtype=float)})
    sharpe = compute_economic_metrics(daily_returns, trades)["sharpe_ratio"]

    assert sortino > sharpe


def test_compute_economic_metrics_sharpe_ratio_uses_returns_in_excess_of_the_risk_free_rate():
    daily_returns = pd.Series([0.02, -0.01, 0.03, -0.02])
    daily_rf = pd.Series([0.0001] * 4)
    trades = pd.DataFrame({"net_return_pct": [0.01]})

    result = compute_economic_metrics(daily_returns, trades, daily_rf)

    excess = daily_returns - daily_rf
    expected_sharpe = np.mean(excess) / np.std(excess, ddof=1) * (252 ** 0.5)
    assert abs(result["sharpe_ratio"] - expected_sharpe) < 1e-6


def test_compute_sortino_ratio_uses_the_risk_free_rate_as_minimum_acceptable_return():
    daily_returns = pd.Series([0.02, -0.01, 0.03, -0.02])
    daily_rf = pd.Series([0.0001] * 4)

    result = compute_sortino_ratio(daily_returns, daily_rf)

    excess = (daily_returns - daily_rf).to_numpy()
    expected = np.mean(excess) / np.sqrt(np.mean(np.minimum(excess, 0) ** 2)) * (252 ** 0.5)
    assert abs(result - expected) < 1e-9


def test_build_daily_capital_deployed_sums_open_position_sizes_after_the_entry_day():
    calendar = _calendar()
    trades = pd.DataFrame({
        "entry_date": [calendar[0], calendar[1]], "exit_date": [calendar[2], calendar[3]],
        "position_size_pct": [0.02, 0.01],
    })

    result = build_daily_capital_deployed(trades, calendar)

    assert result.iloc[:5].tolist() == [0.0, 0.02, 0.03, 0.01, 0.0]


def test_add_cash_interest_credits_the_risk_free_rate_on_undeployed_capital_only():
    index = pd.RangeIndex(3)
    daily_returns = pd.Series([0.001, 0.0, -0.002], index)
    deployed = pd.Series([0.25, 0.0, 1.5], index)  # 1.5 = levered: cash balance is -0.5
    daily_rf = pd.Series([0.0001] * 3, index)

    result = add_cash_interest(daily_returns, deployed, daily_rf)

    expected = [0.001 + 0.75 * 0.0001, 0.0001, -0.002 - 0.5 * 0.0001]
    assert np.allclose(result.to_numpy(), expected)
