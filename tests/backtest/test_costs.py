from src.backtest.costs import apply_transaction_costs


def test_apply_transaction_costs_subtracts_the_round_trip_total():
    # 5bps/side -> 10bps (0.001) round-trip total, subtracted from a 5% gross return.
    net = apply_transaction_costs(gross_return_pct=0.05, cost_bps_per_side=5.0)

    assert abs(net - 0.049) < 1e-9


def test_apply_transaction_costs_can_flip_a_marginal_winner_to_a_net_loser():
    # A gross return smaller than the round-trip cost must net negative -- the whole
    # point of testing "after costs" rather than gross.
    net = apply_transaction_costs(gross_return_pct=0.0005, cost_bps_per_side=5.0)

    assert net < 0
