from src.backtest.atr import compute_atr_dollars, compute_stop_target


def test_compute_atr_dollars_converts_percent_to_price_units():
    # atr_pct is ATR14/close * 100 (Stage 3's definition) -> invert: atr_dollars = atr_pct * close / 100
    assert compute_atr_dollars(atr_pct=2.0, entry_price=100.0) == 2.0
    assert compute_atr_dollars(atr_pct=5.0, entry_price=50.0) == 2.5


def test_compute_stop_target_for_a_long_trade():
    stop, target = compute_stop_target(
        entry_price=100.0, atr_dollars=2.0, direction="long",
        stop_multiplier=2.0, target_multiplier=3.0,
    )

    assert stop == 96.0   # entry - 2*atr
    assert target == 106.0  # entry + 3*atr


def test_compute_stop_target_for_a_short_trade_is_mirrored():
    # For a short, price falling is the WIN direction: target must be BELOW entry,
    # stop must be ABOVE entry (the opposite of long) -- not just re-testing the same
    # arithmetic, since a sign-flip bug here would pass a naive "just checks numbers move"
    # test but produce an inverted (loss-seeking) trade in the real backtest.
    stop, target = compute_stop_target(
        entry_price=100.0, atr_dollars=2.0, direction="short",
        stop_multiplier=2.0, target_multiplier=3.0,
    )

    assert stop == 104.0    # entry + 2*atr (above entry)
    assert target == 94.0   # entry - 3*atr (below entry)
    assert target < entry_price_for_reference(100.0) < stop


def entry_price_for_reference(x):
    return x
