from firstone.risk.manager import KillSwitchState, compute_stops


CFG = {
    "risk": {
        "risk_per_trade": 0.005,
        "sl_atr_mult": 1.0,
        "tp_atr_mult": 1.0,
        "time_stop_bars": 10,
        "max_leverage": 3,
        "daily_loss_limit_r": 3.0,
        "consec_loss_cooldown": 2,
        "cooldown_minutes": 60,
    }
}


def test_compute_stops_long_basic_math():
    s = compute_stops(side=+1, entry=100.0, atr=2.0, cfg=CFG, equity=10_000.0)
    assert s.sl == 98.0 and s.tp == 102.0
    # risk_dollars = 0.5% * 10k = 50; sl_dist = 2; qty = 25
    assert abs(s.qty - 25.0) < 1e-9


def test_compute_stops_short_inverts_levels():
    s = compute_stops(side=-1, entry=100.0, atr=2.0, cfg=CFG, equity=10_000.0)
    assert s.sl == 102.0 and s.tp == 98.0


def test_leverage_cap_throttles_qty():
    # Tiny ATR -> huge raw qty -> cap should kick in.
    s = compute_stops(side=+1, entry=100.0, atr=0.01, cfg=CFG, equity=10_000.0)
    assert s.notional <= CFG["risk"]["max_leverage"] * 10_000.0 + 1e-6


def test_kill_switch_consec_loss_cooldown():
    ks = KillSwitchState()
    t0 = 1_700_000_000_000
    ks.on_trade_close(-1.0, t0, CFG)
    ks.on_trade_close(-1.0, t0 + 60_000, CFG)
    assert not ks.can_trade(t0 + 120_000, CFG)
    # After cooldown expires we can trade again (assuming daily limit not hit).
    assert ks.can_trade(t0 + 61 * 60_000, CFG)


def test_kill_switch_daily_loss_limit_blocks():
    ks = KillSwitchState()
    t0 = 1_700_000_000_000
    ks.on_trade_close(-3.5, t0, CFG)
    assert not ks.can_trade(t0 + 1, CFG)
