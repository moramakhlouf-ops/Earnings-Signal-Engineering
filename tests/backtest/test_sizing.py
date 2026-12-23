from src.backtest.sizing import compute_position_size


def test_compute_position_size_is_zero_at_a_coin_flip():
    assert compute_position_size(predicted_proba=0.5, cap_pct=0.02) == 0.0


def test_compute_position_size_hits_the_full_cap_at_maximum_confidence():
    assert compute_position_size(predicted_proba=1.0, cap_pct=0.02) == 0.02
    # A strong DOWN prediction is just as confident as a strong UP one -- confidence is
    # symmetric around 0.5, so proba=0.0 must also hit the full cap, not zero.
    assert compute_position_size(predicted_proba=0.0, cap_pct=0.02) == 0.02


def test_compute_position_size_scales_linearly_between_the_extremes():
    # proba=0.75 -> confidence = |0.75-0.5|*2 = 0.5 -> half the cap.
    size = compute_position_size(predicted_proba=0.75, cap_pct=0.02)
    assert abs(size - 0.01) < 1e-9
