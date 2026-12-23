"""Adnan explorer: hermetic (no ROM, no ALE)."""
import importlib.util
import pathlib

import numpy as np
import pytest

from src.data.policies.explorer.adnan import Anchored, Balance, Held, TrackBalance, YUVRAJ_REF, make_policy
from src.data.policies.explorer.adnan import run
from src.data.policies.explorer.adnan.balance import hold_len

ROOT = pathlib.Path(__file__).resolve().parents[3]
# The pilot prototype is a local-only file; the equivalence test below skips where it is absent.
_proto = ROOT / "internal notes"
probe = None
if _proto.exists():
    _spec = importlib.util.spec_from_file_location("probe_lib", _proto)
    probe = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(probe)


def frame():
    o = np.zeros((210, 160, 3), np.uint8); o[:] = (50, 100, 50); o[:100] = (100, 150, 200); return o


def ram(t):
    r = np.zeros(128, np.uint8); r[22] = 8 + (t * 7) % 50; r[46] = (t // 5 * 3) % 40; r[49] = 255
    r[27] = 1 + 16; r[28] = 2 + 16; r[59] = (t % 8) << 3
    return r


def drive(pol, seed, n=600):
    pol.reset(seed); o = frame(); return [int(pol.act(o, {'ram': ram(t)})) for t in range(n)]


def test_balance_and_hold_len():
    b = Balance(0.1); assert np.allclose(b.boost(), 0.1 / (1 / 9))
    for _ in range(500): b.update(1)
    assert b.boost()[1] < b.boost()[0]
    bc = Balance(0.1, cap=0.25)
    for _ in range(5000): bc.update(1)
    assert bc.boost()[1] == 0.02
    rng = np.random.default_rng(0)
    for kind in ('geom', 'logn', 'mix'):
        assert all(1 <= hold_len(rng, kind, 8) <= 30 for _ in range(200))
    with pytest.raises(ValueError): hold_len(rng, 'x', 8)


@pytest.mark.parametrize('kind,mk_probe', [
    ('crawler', lambda: probe.Held('crawler', target=0.115, hi=40, cap=0.2, vcap=(14, 40), vfloor=6)),
    ('wanderer', lambda: probe.Held('wanderer', stall_n=40, target=0.115, hi=40, cap=0.2)),
    ('anchored', lambda: probe.Anchored(eps=(0.1, 0.45), target=0.115, hi=40, cap=0.25, aimed=0.5)),
])
@pytest.mark.skipif(probe is None, reason="local pilot prototype not present")
def test_matches_prototype_when_key_bias_none(kind, mk_probe):
    for seed in (0, 3):
        assert drive(make_policy(kind), seed) == drive(mk_probe(), seed)
        assert drive(make_policy(kind, key_bias=np.ones(9)), seed) == drive(mk_probe(), seed)


def test_key_bias_shifts_choice():
    bias = np.ones(9); bias[0] = 6.0
    for kind in ('crawler', 'anchored'):
        base = np.bincount(sum((drive(make_policy(kind), s, 1500) for s in range(4)), []), minlength=9)[0]
        biased = np.bincount(sum((drive(make_policy(kind, key_bias=bias), s, 1500) for s in range(4)), []), minlength=9)[0]
        assert biased > base


def test_trackbalance():
    tb = TrackBalance(planned_steps=1e5); b0 = tb.bias()
    assert b0.shape == (9,) and np.all(b0 >= 0.3) and np.all(b0 <= 6.0)
    assert b0[0] > 1 > b0[1] and b0[7] < 1            # NOOP in deficit, FIRE/RF/LF over share
    c = np.zeros(9); c[0] = 5e4; tb.update(c); assert tb.bias()[0] < b0[0]   # monotone: more of a key -> lower bias
    s = [TrackBalance(planned_steps=1e5) for _ in range(2)]; s[1].update(np.eye(9)[4] * 2e4)
    assert s[1].bias()[4] < s[0].bias()[4]
    assert np.allclose(tb.bias(), tb.bias()) and abs(YUVRAJ_REF['shares'].sum() - 1) < 1e-2


def test_make_policy():
    assert make_policy('anchored').name == 'explorer_anchored' and make_policy('crawler').name == 'explorer_crawler'
    w = make_policy('wanderer'); assert w.name == 'explorer_wanderer' and w.stall_n == 40 and w.cap == 0.2 and w.hi == 40
    c = make_policy('crawler'); assert c.vcap_arg == (14, 40) and c.vfloor_arg == 6 and c.target == 0.115
    a = make_policy('anchored'); assert a.eps_rng == (0.10, 0.45) and a.aimed == 0.5 and a.cap == 0.25 and a.needs_ram
    with pytest.raises(ValueError): make_policy('x')


def test_schedule_deterministic(capsys):
    s1 = run.main(['--dry', '--counts', '4,2,2', '--seed0', '100']); s2 = run.main(['--dry', '--counts', '4,2,2', '--seed0', '100'])
    assert s1 == s2 and len(s1) == 8 and [x[2] for x in s1] == list(range(100, 108))
    assert sorted(k for _, k, _ in s1).count('anchored') == 4
    assert sum(run.counts_from_shares([0.4, 0.3, 0.3], 10)) == 10
