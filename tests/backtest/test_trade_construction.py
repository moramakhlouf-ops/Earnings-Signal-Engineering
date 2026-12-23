import pandas as pd

from src.backtest.trade_construction import build_trade, construct_trades, simulate_trade_exit


def _calendar():
    return pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))


def _prices(rows: dict) -> pd.DataFrame:
    """rows: {date_str: (high, low, close)}"""
    df = pd.DataFrame(
        [(pd.Timestamp(d), h, l, c) for d, (h, l, c) in rows.items()],
        columns=["date", "high", "low", "close"],
    )
    return df.set_index("date")


def test_simulate_trade_exit_hits_target_first_for_a_long_trade():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (101.0, 99.0, 100.5),   # no touch
        "2020-01-06": (102.0, 98.0, 101.0),   # no touch
        "2020-01-07": (106.0, 100.0, 105.5),  # high=106 touches target=105
        "2020-01-08": (110.0, 104.0, 108.0),
        "2020-01-09": (112.0, 106.0, 110.0),
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[5], direction="long",
        stop_price=95.0, target_price=105.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "target"
    assert exit_price == 105.0
    assert exit_date == pd.Timestamp("2020-01-07")


def test_simulate_trade_exit_hits_stop_first_for_a_long_trade():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (101.0, 99.0, 100.5),
        "2020-01-06": (100.0, 94.0, 96.0),   # low=94 touches stop=95
        "2020-01-07": (106.0, 100.0, 105.5),
        "2020-01-08": (110.0, 104.0, 108.0),
        "2020-01-09": (112.0, 106.0, 110.0),
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[5], direction="long",
        stop_price=95.0, target_price=105.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "stop"
    assert exit_price == 95.0
    assert exit_date == pd.Timestamp("2020-01-06")


def test_simulate_trade_exit_falls_back_to_the_fixed_horizon_close_when_neither_is_hit():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (101.0, 99.0, 100.5),
        "2020-01-06": (102.0, 98.0, 101.0),
        "2020-01-07": (103.0, 99.0, 102.0),
        "2020-01-08": (104.0, 100.0, 103.0),
        "2020-01-09": (104.5, 101.0, 103.5),  # exit_date -- neither level touched all week
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[5], direction="long",
        stop_price=95.0, target_price=105.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "time"
    assert exit_price == 103.5
    assert exit_date == pd.Timestamp("2020-01-09")


def test_simulate_trade_exit_resolves_a_same_day_double_touch_to_the_stop():
    # An overnight gap that blows through BOTH levels on the very first day checked --
    # must resolve on day one, not require "settling", and the conservative convention
    # (stop wins) must actually be enforced, not just whichever branch happens first.
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (110.0, 90.0, 92.0),  # high=110 (past target=105) AND low=90 (past stop=95)
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[5], direction="long",
        stop_price=95.0, target_price=105.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "stop"
    assert exit_price == 95.0
    assert exit_date == pd.Timestamp("2020-01-03")


def test_simulate_trade_exit_mirrors_direction_correctly_for_a_short_trade():
    # For a short: target is BELOW entry (price falling = winning), stop is ABOVE.
    # A low touching the target, or a high touching the stop, must trigger correctly --
    # this is the short-side counterpart the long-only tests above can't catch.
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (101.0, 99.0, 100.0),
        "2020-01-06": (102.0, 94.0, 95.0),  # low=94 touches target=94 (short wins)
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[5], direction="short",
        stop_price=104.0, target_price=94.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "target"
    assert exit_price == 94.0
    assert exit_date == pd.Timestamp("2020-01-06")


def _sample_events():
    return pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC"],
        "earnings_date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-02"]),
        "exit_date": pd.to_datetime(["2020-01-09", "2020-01-09", "2020-01-09"]),
        "predicted_proba": [0.9, 0.5, 0.1],  # confident long, exact coinflip (skip), confident short
        "atr_pct": [2.0, 2.0, 2.0],
        "regime_state": [0, 0, 1],
        "favorable_regime": [True, True, False],
        "forward_return_pct": [0.05, 0.0, -0.03],
    })


def _sample_prices():
    calendar = pd.bdate_range("2020-01-02", periods=10)
    rows = []
    for ticker, base in [("AAA", 100.0), ("BBB", 100.0), ("CCC", 100.0)]:
        for i, date in enumerate(calendar):
            # Flat, no-touch price series -- every trade resolves via "time" fallback.
            rows.append({"ticker": ticker, "date": date, "high": base + 1, "low": base - 1, "close": base})
    return pd.DataFrame(rows)


def test_build_trade_assembles_a_full_long_trade():
    events = _sample_events()
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))
    ticker_prices = prices[prices["ticker"] == "AAA"].set_index("date")[["high", "low", "close"]]

    trade = build_trade(
        events.iloc[0], ticker_prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    assert trade["direction"] == "long"
    assert trade["entry_price"] == 100.0
    assert trade["atr_dollars"] == 2.0  # atr_pct=2.0 * entry=100 / 100
    assert trade["stop_price"] == 96.0
    assert trade["target_price"] == 106.0
    assert trade["exit_reason"] == "time"
    assert trade["exit_price"] == 100.0  # flat price series
    assert abs(trade["gross_return_pct"] - 0.0) < 1e-9
    # confidence = |0.9-0.5|*2 = 0.8 -> position_size = 0.02*0.8 = 0.016
    assert abs(trade["position_size_pct"] - 0.016) < 1e-9
    # net_return = gross(0.0) - 10bps round-trip = -0.001
    assert abs(trade["net_return_pct"] - (-0.001)) < 1e-9


def test_build_trade_skips_an_exact_coin_flip():
    events = _sample_events()
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))
    ticker_prices = prices[prices["ticker"] == "BBB"].set_index("date")[["high", "low", "close"]]

    trade = build_trade(
        events.iloc[1], ticker_prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    assert trade is None


def test_build_trade_assembles_a_full_short_trade():
    events = _sample_events()
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))
    ticker_prices = prices[prices["ticker"] == "CCC"].set_index("date")[["high", "low", "close"]]

    trade = build_trade(
        events.iloc[2], ticker_prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    assert trade["direction"] == "short"
    assert trade["stop_price"] == 104.0
    assert trade["target_price"] == 94.0
    # confidence = |0.1-0.5|*2 = 0.8 -> same magnitude as the long case
    assert abs(trade["position_size_pct"] - 0.016) < 1e-9


def test_construct_trades_batches_across_tickers_and_drops_the_skip():
    events = _sample_events()
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    # 3 events in, 1 skipped (exact coinflip) -> 2 trades out.
    assert len(trades) == 2
    assert set(trades["ticker"]) == {"AAA", "CCC"}
    assert set(trades.columns) >= {
        "ticker", "earnings_date", "entry_date", "exit_date", "direction",
        "entry_price", "exit_price", "exit_reason", "atr_dollars", "stop_price",
        "target_price", "position_size_pct", "gross_return_pct", "net_return_pct",
        "predicted_proba", "regime_state", "favorable_regime", "label_forward_return_pct",
    }


def test_construct_trades_skips_a_row_with_missing_atr_without_crashing():
    events = _sample_events()
    events.loc[0, "atr_pct"] = float("nan")
    prices = _sample_prices()
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    # AAA (NaN atr_pct) and BBB (coinflip) both skipped -> only CCC's trade remains.
    assert len(trades) == 1
    assert trades.iloc[0]["ticker"] == "CCC"


def test_build_trade_short_trade_computes_gross_and_net_return_from_a_real_price_move():
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))
    events = pd.DataFrame({
        "ticker": ["DDD"],
        "earnings_date": pd.to_datetime(["2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02"]),
        "exit_date": pd.to_datetime(["2020-01-09"]),
        "predicted_proba": [0.1],  # confident short
        "atr_pct": [2.0],
        "regime_state": [1],
        "favorable_regime": [False],
        "forward_return_pct": [-3.0],
    })
    ticker_prices = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02", "2020-01-06"]),
        "high": [101.0, 99.0],
        "low": [99.0, 93.0],
        "close": [100.0, 94.0],
    }).set_index("date")

    trade = build_trade(
        events.iloc[0], ticker_prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    # entry=100, atr=2 -> stop=104, target=94. Low=93 on 01-06 touches target=94.
    assert trade["exit_reason"] == "target"
    assert trade["exit_price"] == 94.0
    assert trade["entry_price"] == 100.0
    # short: raw_return = (94-100)/100 = -0.06 -> gross = -raw_return = 0.06
    assert abs(trade["gross_return_pct"] - 0.06) < 1e-9
    # net = gross - 10bps round trip = 0.06 - 0.001 = 0.059
    assert abs(trade["net_return_pct"] - 0.059) < 1e-9


def test_build_trade_short_trade_stops_out_with_a_real_price_move():
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))
    events = pd.DataFrame({
        "ticker": ["EEE"],
        "earnings_date": pd.to_datetime(["2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02"]),
        "exit_date": pd.to_datetime(["2020-01-09"]),
        "predicted_proba": [0.1],  # confident short
        "atr_pct": [2.0],
        "regime_state": [1],
        "favorable_regime": [False],
        "forward_return_pct": [4.0],
    })
    ticker_prices = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02", "2020-01-06"]),
        "high": [101.0, 105.0],
        "low": [99.0, 100.0],
        "close": [100.0, 104.0],
    }).set_index("date")

    trade = build_trade(
        events.iloc[0], ticker_prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    # entry=100, atr=2 -> stop=104, target=94. High=105 on 01-06 touches stop=104.
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == 104.0
    # short: raw_return = (104-100)/100 = 0.04 -> gross = -raw_return = -0.04
    assert abs(trade["gross_return_pct"] - (-0.04)) < 1e-9
    assert abs(trade["net_return_pct"] - (-0.041)) < 1e-9


def test_simulate_trade_exit_hits_stop_first_for_a_short_trade():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (101.0, 99.0, 100.0),
        "2020-01-06": (105.0, 100.0, 104.0),  # high=105 touches stop=104
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[5], direction="short",
        stop_price=104.0, target_price=94.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "stop"
    assert exit_price == 104.0
    assert exit_date == pd.Timestamp("2020-01-06")


def test_simulate_trade_exit_resolves_a_same_day_double_touch_to_the_stop_for_a_short_trade():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (110.0, 90.0, 95.0),  # high=110 (past stop=104) AND low=90 (past target=94)
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[5], direction="short",
        stop_price=104.0, target_price=94.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "stop"
    assert exit_price == 104.0
    assert exit_date == pd.Timestamp("2020-01-03")


def test_simulate_trade_exit_ignores_a_breach_on_the_entry_date_itself():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-02": (200.0, 1.0, 100.0),   # entry date itself -- would breach both, must be ignored
        "2020-01-03": (101.0, 99.0, 100.5),
        "2020-01-06": (102.0, 98.0, 101.0),
        "2020-01-07": (103.0, 99.0, 102.0),  # exit_date, no touch
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[3], direction="long",
        stop_price=95.0, target_price=105.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "time"
    assert exit_price == 102.0
    assert exit_date == pd.Timestamp("2020-01-07")


def test_simulate_trade_exit_counts_a_touch_exactly_on_the_exit_date():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (101.0, 99.0, 100.5),
        "2020-01-06": (102.0, 98.0, 101.0),
        "2020-01-07": (106.0, 100.0, 105.5),  # exit_date itself -- high=106 touches target=105
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[3], direction="long",
        stop_price=95.0, target_price=105.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "target"
    assert exit_price == 105.0
    assert exit_date == pd.Timestamp("2020-01-07")


def test_simulate_trade_exit_never_checks_past_the_exit_date():
    calendar = _calendar()
    ticker_prices = _prices({
        "2020-01-03": (101.0, 99.0, 100.5),
        "2020-01-06": (102.0, 98.0, 101.0),
        "2020-01-07": (103.0, 99.0, 101.5),  # exit_date, no touch -> should stop here
        "2020-01-08": (110.0, 90.0, 100.0),  # day AFTER exit_date -- would touch both, must be ignored
    })

    exit_price, exit_date, exit_reason = simulate_trade_exit(
        entry_date=calendar[0], exit_date=calendar[3], direction="long",
        stop_price=95.0, target_price=105.0,
        ticker_prices=ticker_prices, trading_calendar=calendar,
    )

    assert exit_reason == "time"
    assert exit_price == 101.5
    assert exit_date == pd.Timestamp("2020-01-07")


def test_construct_trades_skips_an_event_whose_ticker_has_no_price_data_at_all():
    events = pd.DataFrame({
        "ticker": ["MISSING"],
        "earnings_date": pd.to_datetime(["2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02"]),
        "exit_date": pd.to_datetime(["2020-01-09"]),
        "predicted_proba": [0.9],
        "atr_pct": [2.0],
        "regime_state": [0],
        "favorable_regime": [True],
        "forward_return_pct": [5.0],
    })
    prices = _sample_prices()  # only has AAA, BBB, CCC
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    assert len(trades) == 0


def test_construct_trades_skips_an_event_whose_entry_date_has_no_price_row():
    events = pd.DataFrame({
        "ticker": ["AAA"],
        "earnings_date": pd.to_datetime(["2020-01-02"]),
        "entry_date": pd.to_datetime(["2020-01-02"]),
        "exit_date": pd.to_datetime(["2020-01-09"]),
        "predicted_proba": [0.9],
        "atr_pct": [2.0],
        "regime_state": [0],
        "favorable_regime": [True],
        "forward_return_pct": [5.0],
    })
    # AAA's price history is missing its entry_date row -- a real data gap.
    prices = _sample_prices()
    prices = prices[~((prices["ticker"] == "AAA") & (prices["date"] == pd.Timestamp("2020-01-02")))]
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-02", periods=10))

    trades = construct_trades(
        events, prices, calendar,
        stop_multiplier=2.0, target_multiplier=3.0,
        cost_bps_per_side=5.0, position_size_cap_pct=0.02,
    )

    assert len(trades) == 0
