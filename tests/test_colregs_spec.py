"""
@brief   Sign-convention and COLREGs specification tests for the runtime supervisor.
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

These tests check the supervisor against the domain (what a navigator
expects), not only against its own formulas. The v0 tests document the
original encoding's behaviour so the paper's finding F1 stays reproducible.

Run: python -m pytest tests/test_colregs_spec.py -v
"""
import numpy as np
import pytest

from ship_dynamics.mmg_model import MMGModel
from ship_dynamics.ship_state import ShipState
from ship_dynamics.constants import DT
from environment.intruder_vessel import IntruderVessel
from safety.safety_verifier import COLREGSSafetyVerifier
from safety.cpa_supervisor import CPASupervisor, cpa


def _own(psi=0.0):
    return ShipState(u=1.0, v=0.0, r=0.0, x=0.0, y=0.0, psi=psi, delta=0.0)


# ── frame conventions ─────────────────────────────────────────
@pytest.mark.parametrize("fix", [True, False])
def test_positive_rudder_turns_to_starboard(fix):
    """+rudder -> +yaw -> ship moves to +y (starboard in an x-forward, y-right frame)."""
    m, s = MMGModel(rudder_inflow_fix=fix), _own()
    for _ in range(60):
        s = m.step(s, +20.0)
    assert s.psi > 0.3 and s.y > 0.2


def test_positive_bearing_is_starboard():
    assert IntruderVessel(1.0, 1.0, 0.0).relative_bearing_from(0, 0, 0) > 0
    assert IntruderVessel(1.0, -1.0, 0.0).relative_bearing_from(0, 0, 0) < 0


# ── v1 classification ─────────────────────────────────────────
V1 = COLREGSSafetyVerifier(spec='v1')

@pytest.mark.parametrize("ix,iy,ipsi,expected", [
    (4, 0.2, np.pi,       'HEAD_ON'),      # ahead, reciprocal course
    (4, 0.0, 0.0,         'OVERTAKING'),   # ahead, same course: own ship overtakes
    (-4, 0.0, 0.0,        'OVERTAKEN'),    # astern, same course: own ship stands on
    (3, 3, -np.pi / 2,    'CROSSING'),     # starboard bow, crossing: own ship gives way
    (3, -3, np.pi / 2,    'CROSSING_SO'),  # port bow, crossing: own ship stands on
    (9, 0, np.pi,         'SAFE'),         # beyond 5 L
])
def test_v1_classification(ix, iy, ipsi, expected):
    assert V1.classify(0, 0, 0, ix, iy, ipsi) == expected


# ── v1 obligations ────────────────────────────────────────────
@pytest.mark.parametrize("sit", ['HEAD_ON', 'CROSSING'])
def test_v1_give_way_requires_starboard(sit):
    v = COLREGSSafetyVerifier(spec='v1')
    a_port, ok_port, _ = v.verify(-10.0, sit, 0.1, 3.0)
    a_stbd, ok_stbd, _ = v.verify(+10.0, sit, 0.1, 3.0)
    assert not ok_port and a_port > 0
    assert ok_stbd and a_stbd == 10.0


@pytest.mark.parametrize("sit", ['OVERTAKEN', 'CROSSING_SO'])
def test_v1_stand_on_has_no_turn_obligation(sit):
    v = COLREGSSafetyVerifier(spec='v1')
    for delta in (-3.0, 0.0, 3.0):
        a, ok, _ = v.verify(delta, sit, 2.5, 3.0)
        assert ok and a == delta


def test_v1_close_quarters_forces_action():
    v = COLREGSSafetyVerifier(spec='v1')
    a, ok, _ = v.verify(0.0, 'CROSSING_SO', -0.5, 1.5)
    assert not ok and abs(a) > 10


# ── closed loop: head-on must pass port-to-port ───────────────
def _closed_loop_head_on(spec, offset=0.0, steps=400):
    """Own ship holds zero rudder; only the supervisor steers.
    Returns (min distance, relative bearing of intruder at CPA)."""
    v = COLREGSSafetyVerifier(spec=spec)
    m, s = MMGModel(), _own()
    it = IntruderVessel(6.0, offset, np.pi, u=0.8)
    best = (99.0, 0.0)
    for _ in range(steps):
        brg = it.relative_bearing_from(s.x, s.y, s.psi)
        d = it.distance_to(s.x, s.y)
        sit = (v.classify(s.x, s.y, s.psi, it.x, it.y, it.psi, s.u, it.u)
               if spec == 'v1' else it.colregs_situation(s.x, s.y, s.psi))
        delta, _, _ = v.verify(0.0, sit, brg, d)
        s = m.step(s, delta)
        it.step(DT)
        d = it.distance_to(s.x, s.y)
        if d < best[0]:
            best = (d, it.relative_bearing_from(s.x, s.y, s.psi))
    return best


def test_v1_head_on_passes_port_to_port():
    _, brg_at_cpa = _closed_loop_head_on('v1')
    assert brg_at_cpa < 0, "intruder should pass on own ship's port side (Rule 14)"


def test_v1_past_and_clear_is_safe():
    v = COLREGSSafetyVerifier(spec='v1')
    # intruder 3 L astern, heading away (reciprocal): range is opening
    assert v.classify(0, 0, 0, -3, 0.5, np.pi, own_u=1.0, int_u=0.8) == 'SAFE'
    # same position but closing from astern: own ship is being overtaken
    assert v.classify(0, 0, 0, -3, 0.5, 0.0, own_u=0.5, int_u=1.2) == 'OVERTAKEN'


def test_direction_only_rules_do_not_guarantee_separation():
    """Documents finding F2: correct turn direction from 5 L is not enough
    for a head-on at these speeds; the spec says nothing about separation."""
    dmin, _ = _closed_loop_head_on('v1')
    assert dmin < 0.5


def test_v0_head_on_passes_starboard_to_starboard():
    """Documents finding F1: the original encoding steers to port."""
    _, brg_at_cpa = _closed_loop_head_on('v0')
    assert brg_at_cpa > 0


# ── C3: separation-based supervisor ───────────────────────────
def test_cpa_geometry():
    d, t = cpa(0, 0, 0, 1.0, 10, 0, np.pi, 0.8)     # head-on, collision course
    assert d < 1e-6 and abs(t - 10 / 1.8) < 1e-6
    d, t = cpa(0, 0, 0, 1.0, -5, 0, np.pi, 0.8)     # opening
    assert t < 0


def _closed_loop_cpa(ix, iy, ipsi, iu=0.8, steps=500):
    v = CPASupervisor()
    m, s = MMGModel(rudder_inflow_fix=False), _own()   # training-time plant
    it = IntruderVessel(ix, iy, ipsi, u=iu)
    dmin, brg_min = 99.0, 0.0
    for _ in range(steps):
        d = it.distance_to(s.x, s.y)
        brg = it.relative_bearing_from(s.x, s.y, s.psi)
        sit = v.classify(s.x, s.y, s.psi, it.x, it.y, it.psi, s.u, it.u)
        dc, tc = cpa(s.x, s.y, s.psi, s.u, it.x, it.y, it.psi, it.u)
        delta, _, _ = v.verify_cpa(0.0, sit, brg, d, dc, tc)
        s = m.step(s, delta)
        it.step(DT)
        d = it.distance_to(s.x, s.y)
        if d < dmin:
            dmin, brg_min = d, it.relative_bearing_from(s.x, s.y, s.psi)
    return dmin, brg_min


def test_cpa_supervisor_head_on_keeps_clear_port_to_port():
    dmin, brg = _closed_loop_cpa(12.0, 0.0, np.pi)
    assert dmin > 0.5 and brg < 0


def test_cpa_supervisor_give_way_crossing_keeps_clear():
    # intruder from starboard on a collision course (meets own ship near x=6)
    dmin, _ = _closed_loop_cpa(6.0, 6.0 * 0.8 / 1.0, -np.pi / 2)
    assert dmin > 0.5
