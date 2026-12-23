from src.hypotheses.multiple_testing import apply_bh_correction


def test_apply_bh_correction_matches_the_hand_computed_bh_procedure():
    # Verified by direct computation before writing this test: 5 raw p-values, BH
    # procedure with alpha=0.05: sort ascending, compare p_(i) to (i/m)*alpha.
    # sorted: 0.001, 0.02, 0.03, 0.04, 0.5 ; m=5, thresholds: 0.01, 0.02, 0.03, 0.04, 0.05
    # 0.001<=0.01 pass; 0.02<=0.02 pass; 0.03<=0.03 pass; 0.04<=0.04 pass; 0.5<=0.05 fail
    # -> the first 4 (sorted) are supported, the last is not.
    p_values = [0.001, 0.02, 0.03, 0.04, 0.5]

    result = apply_bh_correction(p_values, alpha=0.05)

    assert result["supported"].sum() == 4
    assert result.loc[4, "supported"] == False


def test_apply_bh_correction_handles_boundary_p_values_of_exactly_zero_and_one():
    p_values = [0.0, 1.0, 0.5]

    result = apply_bh_correction(p_values, alpha=0.05)

    assert result.loc[0, "supported"] == True
    assert len(result) == 3
