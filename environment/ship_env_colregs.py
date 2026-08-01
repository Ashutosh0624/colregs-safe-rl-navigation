"""
COLREGS-Compliant Ship Navigation Environment

Extends ShipEnv (Phase 1 — waypoint navigation) with:
    - Single intruder vessel (constant velocity)
    - COLREGS situation detection (Rules 13, 14, 15, 16, 17)
    - Collision avoidance reward components
    - Extended observation space (8 values vs 4)

This is Phase 2 of the colregs-safe-rl-navigation project.
Phase 1 (waypoint navigation) achieved 92% success rate.
Phase 2 adds collision avoidance while maintaining waypoint tracking.

MDP Formulation (Phase 2):
    State:  [dc, chi_e, dwp, r,           navigation (4)
             d_int, bearing, chi_int, u_int]  intruder (4)
    Action: delta_c ∈ [-35°, +35°] — continuous rudder
    Reward: navigation + colregs_compliance + collision_penalty
    Episode: navigate to waypoint while avoiding intruder

Reference:
    Rohit Deraj et al. (2023) — Section 9 (future work)
    IMO COLREGS — Rules 8, 13, 14, 15, 16, 17

Author: Ashutosh Kumar Tiwari
Date:   26th July 2026
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from ship_dynamics.mmg_model import MMGModel
from ship_dynamics.ship_state import ShipState
from ship_dynamics.constants import DT, DELTA_MAX
from environment.intruder_vessel import IntruderVessel
from safety.safety_verifier import COLREGSSafetyVerifier


class COLREGSEnv(gym.Env):
    """
    COLREGS-Compliant Ship Navigation Environment.

    Extends Phase 1 waypoint navigation with collision avoidance.
    Agent must reach waypoint while complying with COLREGS rules.

    Observation space (8 values, normalized [-1, +1]):
        Navigation (4):
            dc      : Cross-track error
            chi_e   : Course angle error
            dwp     : Distance to waypoint (normalized)
            r       : Yaw rate

        Intruder (4):
            d_int   : Distance to intruder (normalized)
            bearing : Relative bearing of intruder [-1, +1]
            chi_int : Relative heading of intruder [-1, +1]
            u_int   : Intruder speed (normalized)

    Action space (1 value, continuous):
        delta_c : Rudder angle ∈ [-35°, +35°]

    Reward:
        Navigation  : r1 + r2 + r3 + proximity_bonus (from Phase 1)
        COLREGS     : +colregs_bonus if compliant action
        Collision   : -50 penalty on collision
        +100 on goal reached
    """

    metadata = {'render_mode': ['human']}

    # COLREGS encounter types for curriculum learning
    ENCOUNTER_TYPES = ['head_on', 'crossing', 'overtaking', 'random']

    def __init__(self,
                 encounter_type: str = 'random',
                 intruder_enabled: bool = True):
        """
        Initialize COLREGS environment.

        Args:
            encounter_type  : COLREGS scenario to train on
                              'head_on'|'crossing'|'overtaking'|'random'
            intruder_enabled: If False, behaves like Phase 1 ShipEnv
                              (for debugging)
        """
        super().__init__()

        # MMG ship simulator
        self.model = MMGModel()

        self.encounter_type   = encounter_type
        self.intruder_enabled = intruder_enabled

        # Action space — continuous rudder [-35°, +35°]
        self.action_space = spaces.Box(
            low  = np.array([-DELTA_MAX], dtype=np.float32),
            high = np.array([+DELTA_MAX], dtype=np.float32),
            dtype = np.float32
        )

        # Observation space — 8 values
        # [dc, chi_e, dwp, r, d_int, bearing, chi_int, u_int]
        self.observation_space = spaces.Box(
            low  = np.array([-1., -1.,  0., -1.,  0., -1., -1.,  0.],
                            dtype=np.float32),
            high = np.array([ 1.,  1.,  1.,  1.,  1.,  1.,  1.,  1.],
                            dtype=np.float32),
            dtype = np.float32
        )

        # Environment parameters (same as Phase 1)
        self.dt        = DT
        self.max_steps = 300
        self.goal_tol  = 0.5
        self.min_dist  = 8.0
        self.max_dist  = 28.0

        # Normalization bounds
        self.dc_max   = 10.0
        self.dwp_max  = 40.0
        self.r_max    = 2.0
        self.dint_max = 20.0   # max intruder distance for norm

        # Episode state
        self.state       = None
        self.goal        = None
        self.intruder    = None
        self.n_steps     = 0
        self.initial_pos = (0.0, 0.0)

        # COLREGS tracking
        self.colregs_violations = 0

        # Z3 Safety Verifier
        self.verifier = COLREGSSafetyVerifier(verbose=False)
        self.z3_overrides = 0
        self.z3_overhead_ms = 0.0
        self.colregs_compliances = 0

    # ── RESET ─────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """
        Reset environment for new episode.

        Initializes ownship, random waypoint, and intruder vessel.
        Intruder is placed for the specified encounter type.
        """
        super().reset(seed=seed)

        # Ownship initial state (same as Phase 1)
        self.state = ShipState(
            u=1.0, v=0.0, r=0.0,
            x=0.0, y=0.0, psi=0.0, delta=0.0
        )

        # Random waypoint (same as Phase 1)
        dist  = self.np_random.uniform(self.min_dist, self.max_dist)
        angle = self.np_random.uniform(0, 2 * np.pi)
        self.goal = (dist * np.cos(angle),
                     dist * np.sin(angle))

        # Initialize intruder vessel
        if self.intruder_enabled:
            self.intruder = IntruderVessel.random_encounter(
                own_x         = self.state.x,
                own_y         = self.state.y,
                own_psi       = self.state.psi,
                encounter_type= self.encounter_type,
                np_random     = self.np_random
            )
        else:
            self.intruder = None

        self.n_steps             = 0
        self.colregs_violations  = 0
        self.colregs_compliances = 0

        return self._get_observation(), {}

    # ── STEP ──────────────────────────────────────────────────
    def step(self, action):
        """
        Execute one time step.

        1. Z3 verify action
        2. Apply verified action → MMG simulator
        3. Advance intruder (constant velocity)
        4. Compute navigation errors
        5. Check COLREGS situation
        6. Compute reward
        7. Check termination
        """
        delta_c = float(np.clip(action[0], -DELTA_MAX, DELTA_MAX))

        # Z3 Safety Verification — BEFORE executing action
        if self.intruder is not None:
            situation_pre = self._get_colregs_situation()
            bearing = self.intruder.relative_bearing_from(
                self.state.x, self.state.y, self.state.psi)
            d_int = self.intruder.distance_to(
                self.state.x, self.state.y)
            delta_c, is_safe, overhead = self.verifier.verify(
                delta_c   = delta_c,
                situation = situation_pre,
                bearing   = bearing,
                d_int     = d_int
            )
            self.z3_overhead_ms += overhead
            if not is_safe:
                self.z3_overrides += 1

        # Advance ownship — with verified safe action
        self.state   = self.model.step(self.state, delta_c)
        self.n_steps += 1

        # Advance intruder
        if self.intruder is not None:
            self.intruder.step(self.dt)

        # Navigation errors
        dc    = self._cross_track_error()
        chi_e = self._course_angle_error()
        dwp   = self._distance_to_goal()

        # COLREGS situation
        situation = self._get_colregs_situation()

        # Reward
        reward = self._compute_reward(dc, chi_e, dwp, situation, delta_c)

        # Termination
        terminated, truncated = self._check_done(dwp, situation)

        # Terminal bonus
        if terminated and dwp < self.goal_tol:
            reward += 100.0

        obs  = self._get_observation()
        info = {
            'dc'                 : dc,
            'chi_e'              : np.degrees(chi_e),
            'dwp'                : dwp,
            'r'                  : self.state.r,
            'delta'              : self.state.delta,
            'n_steps'            : self.n_steps,
            'colregs_situation'  : situation,
            'colregs_violations' : self.colregs_violations,
            'colregs_compliances': self.colregs_compliances,
            'z3_overrides'       : self.z3_overrides,
            'z3_overhead_ms'     : self.z3_overhead_ms,
        }
        return obs, reward, terminated, truncated, info
    # ── NAVIGATION CALCULATIONS ───────────────────────────────

    def _cross_track_error(self) -> float:
        """Cross-track error — same as Phase 1. Eq. 19."""
        xi, yi = self.initial_pos
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y

        path_vec = np.array([xg - xi, yg - yi])
        path_len = np.linalg.norm(path_vec)
        if path_len < 1e-6:
            return 0.0

        v1_hat = path_vec / path_len
        v2     = np.array([xg - x, yg - y])
        return float(v2[0] * v1_hat[1] - v2[1] * v1_hat[0])

    def _course_angle_error(self) -> float:
        """Course angle error — same as Phase 1. Eq. 20."""
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y

        x_dot = (self.state.u * np.cos(self.state.psi)
               - self.state.v * np.sin(self.state.psi))
        y_dot = (self.state.u * np.sin(self.state.psi)
               + self.state.v * np.cos(self.state.psi))

        chi   = np.arctan2(y_dot, x_dot)
        chi_d = np.arctan2(yg - y, xg - x)
        chi_e = np.arctan2(np.sin(chi - chi_d),
                           np.cos(chi - chi_d))
        return float(chi_e)

    def _distance_to_goal(self) -> float:
        """Euclidean distance to waypoint. Eq. 22."""
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y
        return float(np.sqrt((xg - x)**2 + (yg - y)**2))

    def _get_colregs_situation(self) -> str:
        """Get current COLREGS situation with intruder."""
        if self.intruder is None:
            return 'SAFE'
        return self.intruder.colregs_situation(
            self.state.x, self.state.y, self.state.psi
        )

    # ── REWARD FUNCTION ───────────────────────────────────────

    def _compute_reward(self,
                        dc       : float,
                        chi_e    : float,
                        dwp      : float,
                        situation: str,
                        delta_c  : float) -> float:
        """
        Compute step reward — Phase 2 (navigation + COLREGS).

        Navigation reward (same as Phase 1 v4):
            r1 = 2*exp(-dc²/12.5) - 1      cross-track
            r2 = 1.3*exp(-10|chi_e|) - 0.3  course angle
            r3 = -(dwp/max_dist)             distance
            proximity = 3*(1-dwp) if dwp<1L

        COLREGS reward (new in Phase 2):
            HEAD_ON   : starboard turn → +colregs_bonus
                        port turn     → -violation_penalty
            CROSSING  : give-way (starboard turn) → +bonus
                        maintain course           → -penalty
            OVERTAKING: keep clear → +bonus
            COLLISION : -50 penalty (large)
        """
        # ── Navigation reward (Phase 1 v4) ───────────────────
        r1 = 2.0 * np.exp(-dc**2 / 12.5) - 1.0
        r2 = 1.3 * np.exp(-10.0 * abs(chi_e)) - 0.3
        r3 = -(dwp / self.max_dist)

        if dwp < 1.0:
            proximity_bonus = 3.0 * (1.0 - dwp)
        else:
            proximity_bonus = 0.0

        nav_reward = r1 + r2 + r3 + proximity_bonus

        # ── COLREGS reward (Phase 2) ──────────────────────────
        colregs_reward = 0.0

        if self.intruder is None or situation == 'SAFE':
            pass  # No COLREGS action needed

        elif situation == 'COLLISION':
            # Hard penalty — collision happened
            colregs_reward = -50.0
            self.colregs_violations += 1

        elif situation == 'HEAD_ON':
            # Rule 14: Both vessels alter to STARBOARD
            # Starboard turn = negative rudder angle
            if delta_c < -5.0:
                # Correct — turning starboard (away from intruder)
                colregs_reward = +2.0
                self.colregs_compliances += 1
            elif delta_c > 5.0:
                # Wrong — turning port (toward intruder)
                colregs_reward = -2.0
                self.colregs_violations += 1

        elif situation == 'CROSSING':
            # Rule 15/16: Give-way vessel — alter to STARBOARD
            if delta_c < -5.0:
                colregs_reward = +2.0
                self.colregs_compliances += 1
            elif delta_c > 5.0:
                colregs_reward = -2.0
                self.colregs_violations += 1

        elif situation == 'OVERTAKING':
            # Rule 13: Overtaking vessel keeps clear
            # Action: slow down or alter course
            d_int = self.intruder.distance_to(self.state.x,
                                              self.state.y)
            if d_int > IntruderVessel.SAFETY_RADIUS:
                colregs_reward = +1.0
                self.colregs_compliances += 1
            else:
                colregs_reward = -1.0
                self.colregs_violations += 1

        return float(nav_reward + colregs_reward)

    # ── TERMINATION CONDITIONS ────────────────────────────────

    def _check_done(self, dwp: float, situation: str) -> tuple:
        """
        Check termination — Phase 2.

        Same as Phase 1 v4 + collision termination.
        """
        terminated = False
        truncated  = False

        # Collision — immediate termination
        if situation == 'COLLISION':
            terminated = True
            return terminated, truncated

        # Goal reached
        if dwp < self.goal_tol:
            terminated = True
            return terminated, truncated

        # Passed goal + moving away (Phase 1 v4 condition)
        xi, yi = self.initial_pos
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y

        v1    = np.array([xg - xi, yg - yi])
        v2    = np.array([xg - x,  yg - y])
        x_dot = (self.state.u * np.cos(self.state.psi)
               - self.state.v * np.sin(self.state.psi))
        y_dot = (self.state.u * np.sin(self.state.psi)
               + self.state.v * np.cos(self.state.psi))
        U_vec = np.array([x_dot, y_dot])

        cond1 = np.dot(v1, v2) < 0
        cond2 = np.dot(U_vec, v2) < 0
        cond3 = dwp > 5.0

        if cond1 and cond2 and cond3:
            terminated = True
            return terminated, truncated

        # Max steps
        if self.n_steps >= self.max_steps:
            truncated = True

        return terminated, truncated

    # ── OBSERVATION ───────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """
        Get normalized observation — 8 values.

        Navigation (4): [dc, chi_e, dwp, r]
        Intruder   (4): [d_int, bearing, chi_int, u_int]

        If no intruder: intruder obs = [1, 0, 0, 0]
        (d_int=1 means max normalized distance = no threat)
        """
        # Navigation obs (same as Phase 1)
        dc    = self._cross_track_error()
        chi_e = self._course_angle_error()
        dwp   = self._distance_to_goal()
        r     = self.state.r

        dc_norm    = float(np.clip(dc    / self.dc_max,  -1., 1.))
        chi_e_norm = float(np.clip(chi_e / np.pi,        -1., 1.))
        dwp_norm   = float(np.clip(dwp   / self.dwp_max,  0., 1.))
        r_norm     = float(np.clip(r     / self.r_max,   -1., 1.))

        # Intruder obs
        if self.intruder is not None:
            d_int   = self.intruder.distance_to(self.state.x,
                                                self.state.y)
            bearing = self.intruder.relative_bearing_from(
                self.state.x, self.state.y, self.state.psi
            )
            # Relative heading of intruder
            chi_int = self.intruder.psi - self.state.psi
            chi_int = np.arctan2(np.sin(chi_int), np.cos(chi_int))

            dint_norm    = float(np.clip(d_int / self.dint_max, 0., 1.))
            bearing_norm = float(np.clip(bearing / np.pi,       -1., 1.))
            chiint_norm  = float(np.clip(chi_int / np.pi,       -1., 1.))
            uint_norm    = float(np.clip(self.intruder.u / 1.5,  0., 1.))
        else:
            # No intruder — safe values
            dint_norm    = 1.0   # max distance = no threat
            bearing_norm = 0.0
            chiint_norm  = 0.0
            uint_norm    = 0.0

        return np.array([
            dc_norm, chi_e_norm, dwp_norm, r_norm,
            dint_norm, bearing_norm, chiint_norm, uint_norm
        ], dtype=np.float32)

    # ── UTILITY ───────────────────────────────────────────────

    def get_goal(self):
        """Return current goal waypoint."""
        return self.goal

    def get_ship_state(self):
        """Return current ShipState."""
        return self.state

    def get_intruder_state(self):
        """Return current intruder state (or None)."""
        return self.intruder.get_state() if self.intruder else None

    def close(self):
        """Cleanup."""
        pass