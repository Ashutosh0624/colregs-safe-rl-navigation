"""
Z3 SMT Safety Verifier — COLREGS Runtime Verification

Implements Simplex/RTA (Runtime Assurance) architecture:
    PPO Agent → proposes action
    Z3 Verifier → checks COLREGS constraints
    Safe   → execute PPO action
    Unsafe → override with safe recovery action

COLREGS Rules Formalized:
    Rule 13: Overtaking — keep clear
    Rule 14: Head-on    — both alter to starboard
    Rule 15: Crossing   — give-way vessel alters to starboard
    Rule 16: Give-way   — take early and substantial action
    Rule 17: Stand-on   — maintain course and speed

Z3 Verification overhead: target < 5ms per step
(Reference: LLM-FAV paper — 3.56ms Z3 overhead achieved)

Author: Ashutosh Kumar Tiwari
Date:   26th July 2026
"""

import time
import numpy as np
from z3 import (
    Real, Bool, Solver, Implies, And, Or, Not,
    sat, unsat, ArithRef
)


class COLREGSSafetyVerifier:
    """
    Z3 SMT-based runtime safety verifier for COLREGS compliance.

    Architecture: Simplex/RTA
        1. PPO proposes action delta_c
        2. Z3 checks if action violates COLREGS
        3. If safe   → execute delta_c
        4. If unsafe → compute minimal safe override

    COLREGS constraints are encoded as Z3 SMT formulas.
    Verification runs at every timestep — must be fast (<5ms).

    Usage:
        verifier = COLREGSSafetyVerifier()
        safe_action, verified, overhead_ms = verifier.verify(
            delta_c   = ppo_action,
            situation = 'HEAD_ON',
            bearing   = rel_bearing,
            d_int     = distance_to_intruder
        )
    """

    # COLREGS angle thresholds (radians)
    HEAD_ON_THRESHOLD   = np.radians(15.0)   # ±15° = head-on
    OVERTAKING_THRESHOLD= np.radians(112.5)  # ±112.5° = overtaking
    SAFE_DISTANCE       = 5.0                # 5L = safe zone

    # Override action — starboard turn (degrees)
    STARBOARD_OVERRIDE  = -15.0   # 15° starboard
    STANDBY_ACTION      =   0.0   # maintain course

    def __init__(self, verbose: bool = False):
        """
        Initialize Z3 safety verifier.

        Args:
            verbose: Print verification details each step
        """
        self.verbose  = verbose

        # Statistics
        self.total_checks     = 0
        self.safe_count       = 0
        self.override_count   = 0
        self.total_overhead_ms = 0.0

        # Z3 symbolic variables
        self._delta_c  = Real('delta_c')   # rudder command
        self._bearing  = Real('bearing')   # relative bearing (rad)
        self._d_int    = Real('d_int')     # distance to intruder

    # ── COLREGS CONSTRAINTS ───────────────────────────────────

    def _constraint_head_on(self) -> ArithRef:
        """
        Rule 14 — Head-on situation.

        When two vessels approach head-on, BOTH must alter
        course to starboard (negative rudder in our convention).

        Constraint: IF head-on THEN delta_c < 0
        (starboard turn = negative rudder angle)
        """
        is_head_on = And(
            self._bearing > -self.HEAD_ON_THRESHOLD,
            self._bearing <  self.HEAD_ON_THRESHOLD,
            self._d_int   <  self.SAFE_DISTANCE
        )
        # Must turn starboard (delta_c < 0)
        return Implies(is_head_on, self._delta_c < 0)

    def _constraint_crossing(self) -> ArithRef:
        """
        Rule 15/16 — Crossing situation.

        When intruder is on starboard side (positive bearing),
        ownship is give-way vessel — must alter to starboard.

        Constraint: IF crossing (intruder starboard) THEN delta_c < 0
        """
        is_crossing = And(
            self._bearing >  self.HEAD_ON_THRESHOLD,
            self._bearing <  self.OVERTAKING_THRESHOLD,
            self._d_int   <  self.SAFE_DISTANCE
        )
        # Give-way: alter to starboard
        return Implies(is_crossing, self._delta_c < 0)

    def _constraint_overtaking(self) -> ArithRef:
        """
        Rule 13 — Overtaking situation.

        Overtaking vessel must keep clear of vessel being overtaken.
        No specific rudder direction — just maintain safe distance.

        Constraint: IF overtaking AND too close THEN |delta_c| > 5
        (must take action — either direction)
        """
        is_overtaking = And(
            self._bearing > self.OVERTAKING_THRESHOLD,
            self._d_int   < self.SAFE_DISTANCE
        )
        # Must take evasive action
        must_act = Or(
            self._delta_c >  5.0,
            self._delta_c < -5.0
        )
        return Implies(is_overtaking, must_act)

    def _constraint_collision_zone(self) -> ArithRef:
        """
        General collision avoidance — any direction.

        When intruder is very close (<2L), must take action.
        This is Rule 8 — action to avoid collision.

        Constraint: IF d_int < 2L THEN |delta_c| > 10
        """
        is_critical = self._d_int < 2.0
        must_act_hard = Or(
            self._delta_c >  10.0,
            self._delta_c < -10.0
        )
        return Implies(is_critical, must_act_hard)

    def _get_all_constraints(self) -> list:
        """Return all COLREGS constraints as Z3 formulas."""
        return [
            self._constraint_head_on(),
            self._constraint_crossing(),
            self._constraint_overtaking(),
            self._constraint_collision_zone(),
        ]

    # ── MAIN VERIFY FUNCTION ──────────────────────────────────

    def verify(self,
               delta_c   : float,
               situation : str,
               bearing   : float,
               d_int     : float) -> tuple:
        """
        Verify PPO action against COLREGS constraints.

        Core function — called at every timestep.
        Target overhead: < 5ms per call.

        Args:
            delta_c   : PPO proposed rudder command (degrees)
            situation : COLREGS situation string
            bearing   : Relative bearing to intruder (radians)
            d_int     : Distance to intruder (ship lengths)

        Returns:
            safe_action  : float — verified safe action
            is_safe      : bool  — True if PPO action was safe
            overhead_ms  : float — Z3 verification time (ms)
        """
        t_start = time.perf_counter()
        self.total_checks += 1

        # SAFE situation — no verification needed
        if situation == 'SAFE' or d_int > self.SAFE_DISTANCE:
            overhead_ms = (time.perf_counter() - t_start) * 1000
            self.safe_count += 1
            self.total_overhead_ms += overhead_ms
            return float(delta_c), True, overhead_ms

        # ── Z3 Verification ───────────────────────────────────
        s = Solver()

        # Fix concrete values
        s.add(self._delta_c == delta_c)
        s.add(self._bearing  == bearing)
        s.add(self._d_int    == d_int)

        # Add COLREGS constraints
        constraints = self._get_all_constraints()
        for c in constraints:
            s.add(c)

        result = s.check()
        overhead_ms = (time.perf_counter() - t_start) * 1000
        self.total_overhead_ms += overhead_ms

        if result == sat:
            # Action is SAFE — all constraints satisfied
            self.safe_count += 1
            if self.verbose:
                print(f"  Z3 ✅ SAFE   | {situation:10s} | "
                      f"delta_c={delta_c:6.1f}° | "
                      f"d_int={d_int:.2f}L | "
                      f"{overhead_ms:.2f}ms")
            return float(delta_c), True, overhead_ms

        else:
            # Action UNSAFE — compute override
            self.override_count += 1
            safe_action = self._compute_override(situation, bearing, d_int)

            if self.verbose:
                print(f"  Z3 ❌ UNSAFE | {situation:10s} | "
                      f"delta_c={delta_c:6.1f}° → "
                      f"override={safe_action:6.1f}° | "
                      f"d_int={d_int:.2f}L | "
                      f"{overhead_ms:.2f}ms")

            return float(safe_action), False, overhead_ms

    # ── OVERRIDE COMPUTATION ──────────────────────────────────

    def _compute_override(self,
                          situation: str,
                          bearing  : float,
                          d_int    : float) -> float:
        """
        Compute minimal safe override action.

        Called when PPO action violates COLREGS.
        Returns the simplest action that satisfies constraints.

        Override strategy:
            HEAD_ON   → starboard turn (-15°)
            CROSSING  → starboard turn (-15°)
            OVERTAKING→ port turn (+15°) to pass behind
            COLLISION → hard starboard (-35°)
        """
        if d_int < 1.0:
            # Critical — hard starboard
            return -35.0

        if situation == 'HEAD_ON':
            return self.STARBOARD_OVERRIDE   # -15°

        elif situation == 'CROSSING':
            return self.STARBOARD_OVERRIDE   # -15°

        elif situation == 'OVERTAKING':
            return +15.0   # port — pass behind intruder

        else:
            return self.STANDBY_ACTION   # maintain

    # ── STATISTICS ────────────────────────────────────────────

    def get_statistics(self) -> dict:
        """
        Return verification statistics for the episode/session.

        Returns dict with:
            total_checks   : int
            safe_count     : int
            override_count : int
            override_rate  : float (%)
            avg_overhead_ms: float
        """
        if self.total_checks == 0:
            return {}

        return {
            'total_checks'   : self.total_checks,
            'safe_count'     : self.safe_count,
            'override_count' : self.override_count,
            'override_rate'  : 100 * self.override_count / self.total_checks,
            'avg_overhead_ms': self.total_overhead_ms / self.total_checks,
            'total_overhead_ms': self.total_overhead_ms,
        }

    def reset_statistics(self) -> None:
        """Reset statistics for new episode."""
        self.total_checks      = 0
        self.safe_count        = 0
        self.override_count    = 0
        self.total_overhead_ms = 0.0

    def print_statistics(self) -> None:
        """Print verification statistics."""
        stats = self.get_statistics()
        if not stats:
            print("No verifications yet.")
            return

        print("\n" + "=" * 50)
        print("Z3 Safety Verifier Statistics")
        print("=" * 50)
        print(f"Total checks    : {stats['total_checks']}")
        print(f"Safe actions    : {stats['safe_count']}")
        print(f"Overrides       : {stats['override_count']}")
        print(f"Override rate   : {stats['override_rate']:.1f}%")
        print(f"Avg overhead    : {stats['avg_overhead_ms']:.3f} ms")
        print(f"Total overhead  : {stats['total_overhead_ms']:.1f} ms")