"""
@brief   Separation-based runtime supervisor (condition C3): COLREGs v1 roles
         plus a closest-point-of-approach (CPA) hazard check.
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

The v1 spec only constrains the direction of a turn (finding F2). This
supervisor states the hazard itself: it predicts the distance at the
closest point of approach (DCPA) and the time to it (TCPA) under constant
velocities, and only demands action when the predicted separation is too
small. The obligation is then encoded in Z3 as before, so the check stays
a formal one; what changes is what it refers to.

    risk      := 0 < TCPA < T_H  and  DCPA < D_SAFE  and  range < R_ACT
    give-way  (HEAD_ON, CROSSING):      risk -> delta >= DELTA_MIN   (Rule 8: substantial, starboard)
    overtaking (own ship overtakes):    risk -> |delta| >= DELTA_MIN, turning away
    stand-on  (OVERTAKEN, CROSSING_SO): risk and range < R_17B -> delta >= DELTA_MIN  (Rule 17(b))

R_ACT = 10 L because a starboard turn started at 5 L cannot avoid a
head-on collision on this plant (tests/test_colregs_spec.py).
Units: lengths in ship lengths L, time non-dimensional, angles in degrees
for the rudder and radians for headings.
"""
import time
import numpy as np
from z3 import Real, Solver, Implies, And, Or, BoolVal, sat

from safety.safety_verifier import COLREGSSafetyVerifier


def cpa(own_x, own_y, own_psi, own_u, int_x, int_y, int_psi, int_u):
    """Return (dcpa, tcpa) for constant-velocity motion. tcpa < 0 = opening."""
    rx, ry = int_x - own_x, int_y - own_y
    vx = int_u * np.cos(int_psi) - own_u * np.cos(own_psi)
    vy = int_u * np.sin(int_psi) - own_u * np.sin(own_psi)
    v2 = vx * vx + vy * vy
    if v2 < 1e-9:
        return float(np.hypot(rx, ry)), float('inf')
    t = -(rx * vx + ry * vy) / v2
    return float(np.hypot(rx + vx * t, ry + vy * t)), float(t)


class CPASupervisor(COLREGSSafetyVerifier):
    R_ACT     = 10.0    # activation range (L)
    D_SAFE    = 2.0     # required predicted separation (L), = near-miss threshold
    T_H       = 30.0    # look-ahead horizon (non-dim time, about 100 steps)
    R_17B     = 3.0     # stand-on vessel acts inside this range (Rule 17(b))
    DELTA_MIN = 20.0    # substantial action (deg)

    def __init__(self, verbose=False):
        super().__init__(verbose=verbose, spec='v1')
        self.SAFE_DISTANCE = self.R_ACT          # classify() out to R_ACT
        self._risk = Real('risk_flag')           # 1 = risk, 0 = no risk

    def _obligation(self, situation, bearing, d_int):
        dc = self._delta_c
        if situation in self.V1_GIVE_WAY_STBD:
            return dc >= self.DELTA_MIN
        if situation == 'OVERTAKING':
            return dc <= -self.DELTA_MIN if bearing > 0 else dc >= self.DELTA_MIN
        if situation in self.V1_STAND_ON and d_int < self.R_17B:
            return dc >= self.DELTA_MIN
        return BoolVal(True)

    def verify_cpa(self, delta_c, situation, bearing, d_int, dcpa, tcpa):
        """Same return contract as verify(): (action, was_safe, overhead_ms)."""
        t0 = time.perf_counter()
        self.total_checks += 1
        risk = (0.0 < tcpa < self.T_H) and dcpa < self.D_SAFE and d_int < self.R_ACT
        s = Solver()
        s.add(self._delta_c == delta_c, self._risk == (1 if risk else 0))
        s.add(Implies(self._risk == 1, self._obligation(situation, bearing, d_int)))
        ok = s.check() == sat
        ms = (time.perf_counter() - t0) * 1000
        self.total_overhead_ms += ms
        if ok:
            self.safe_count += 1
            return float(delta_c), True, ms
        self.override_count += 1
        if situation == 'OVERTAKING' and bearing > 0:
            return -self.DELTA_MIN, False, ms
        return (35.0 if d_int < 1.0 else self.DELTA_MIN), False, ms
