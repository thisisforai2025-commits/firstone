from firstone.backtest.costs import CostModel, from_config


def test_one_way_and_roundtrip_costs():
    m = CostModel(taker_fee_bps=4.0, slippage_bps=1.5)
    one = m.one_way_cost_frac()
    assert abs(one - 5.5e-4) < 1e-12
    assert abs(m.roundtrip_cost_frac() - 2 * 5.5e-4) < 1e-12


def test_entry_exit_slippage_direction():
    m = CostModel(taker_fee_bps=0.0, slippage_bps=10.0)
    # Buying: pay up; selling: receive less.
    assert m.apply_entry(100.0, +1) > 100.0
    assert m.apply_entry(100.0, -1) < 100.0
    # Closing a long is a sell -> receive less.
    assert m.apply_exit(100.0, +1) < 100.0
    assert m.apply_exit(100.0, -1) > 100.0


def test_fee_dollars_scales_with_notional():
    m = CostModel(taker_fee_bps=10.0, slippage_bps=0.0)
    assert abs(m.fee_dollars(10_000.0) - 10.0) < 1e-9


def test_from_config():
    m = from_config({"costs": {"taker_fee_bps": 7.0, "slippage_bps": 2.0}})
    assert m.taker_fee_bps == 7.0 and m.slippage_bps == 2.0
