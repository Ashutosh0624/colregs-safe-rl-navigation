"""
Ship Navigation Gymnasium Environment

Implements OpenAI Gymnasium interface for ship path following.
RL agent learns to navigate the KCS ship to target waypoint.

MDP Formulation:
    State:   [dc, chi_e, dwp, r] -> navigation errors + yaw rate
    Action:  delta_c ∈ [-35°, +35°] — continuous rudder angle
    Transition: MMG simulator applies action each step
    Reward:  cross-track + course angle + distance + proximity bonus
    Episode: ship navigates from origin to random waypoint

Changes v3 (26th July 2026):
    - max_steps      : 160 → 300  (more time to reach distant waypoints)
    - proximity_bonus: added      (extra reward when dwp < 2.0L)

Changes v4 (26th July 2026):
    r3 = -(dwp / max_dist)              distance       [0,-1]
    proximity = 3*(1-dwp) if dwp < 1.0L else 0        [v4]

Reference:
    Rohit Deraj et al. (2023) — Sections 4.1, 4.2, 4.3, 4.4
    NTNU / IIT Madras

Author: Ashutosh Kumar Tiwari
Date:   26th July 2026
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from ship_dynamics.mmg_model import MMGModel
from ship_dynamics.ship_state import ShipState
from ship_dynamics.constants import DT, DELTA_MAX


class ShipEnv(gym.Env):
    """
    Ship Navigation Environment — Gymnasium interface.

    Agent controls the rudder angle to navigate ship
    from origin to a randomly selected waypoint.

    Observation space (4 values, normalized [-1, +1]):
        dc    : Cross-track error (perpendicular distance from path)
        chi_e : Course angle error (heading vs desired direction)
        dwp   : Distance to waypoint
        r     : Yaw rate

    Action space (1 value, continuous):
        delta_c : Rudder angle command ∈ [-35°, +35°]

    Reward:
        r1 = 2*exp(-dc²/12.5) - 1        cross-track    (Eq. 23)
        r2 = 1.3*exp(-10|chi_e|) - 0.3   course angle   (Eq. 24)
        r3 = -dwp/4 -> -dwp/8 (new change) distance       (Eq. 25)
        proximity_bonus = 2*(2-dwp) if dwp < 2.0L else 0  [v3]
        +100 on goal reached

    Reference: Rohit et al. (2023) — Section 4
    """

    metadata = {'render_mode': ['human']}

    def __init__(self):
        super().__init__()

        # MMG ship simulator
        self.model = MMGModel()

        # Action space — continuous rudder angle [-35°, +35°]
        # Key upgrade over Rohit's discrete DQN {-35, 0, +35}
        self.action_space = spaces.Box(
            low  = np.array([-DELTA_MAX], dtype=np.float32),
            high = np.array([+DELTA_MAX], dtype=np.float32),
            dtype = np.float32
        )

        # Observation space — 4 values normalized to [-1, +1]
        # [dc, chi_e, dwp, r]
        # Reference: Rohit et al. (2023) — Section 4.1
        self.observation_space = spaces.Box(
            low  = np.array([-1.0, -1.0, 0.0, -1.0], dtype=np.float32),
            high = np.array([+1.0, +1.0, +1.0, +1.0], dtype=np.float32),
            dtype = np.float32
        )

        # Environment parameters
        self.dt       = DT           # time step (non-dimensional)
        self.max_steps = 300         # v3: 160 → 300 (more time per episode)
        self.goal_tol  = 0.5         # goal tolerance (0.5L) — Section 4.4
        self.min_dist  = 8.0         # min waypoint distance (8L)
        self.max_dist  = 28.0        # max waypoint distance (28L)

        # Normalization bounds
        self.dc_max  = 10.0          # max cross-track error for norm
        self.dwp_max = 40.0          # max distance for normalization
        self.r_max   = 2.0           # max yaw rate for normalization

        # Episode state
        self.state       = None      # current ShipState
        self.goal        = None      # (xg, yg) waypoint
        self.n_steps     = 0         # current step count
        self.initial_pos = (0.0, 0.0)  # always start at origin

    # ── RESET ─────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """
        Reset environment for new episode.

        Ship starts at origin, heading=0°, speed=design speed.
        Waypoint randomly chosen at distance 8L–28L.

        Reference: Rohit et al. (2023) — Section 4.4

        Returns:
            obs  : Initial state observation
            info : Empty dict (Gymnasium requirement)
        """
        super().reset(seed=seed)

        # Fixed initial conditions — Rohit Section 4.4
        # "Initial waypoint, velocity and heading fixed at
        #  (0,0), 1, and 0 degrees respectively"
        self.state = ShipState(
            u     = 1.0,   # design speed
            v     = 0.0,   # no sway
            r     = 0.0,   # no yaw
            x     = 0.0,   # origin
            y     = 0.0,
            psi   = 0.0,   # facing positive X
            delta = 0.0    # rudder centered
        )

        # Random waypoint — uniform distance and direction
        # Reference: Rohit et al. (2023) — Section 4.4
        dist  = self.np_random.uniform(self.min_dist, self.max_dist)
        angle = self.np_random.uniform(0, 2 * np.pi)
        self.goal = (dist * np.cos(angle),
                     dist * np.sin(angle))

        self.n_steps = 0

        obs  = self._get_observation()
        info = {}
        return obs, info

    # ── STEP ──────────────────────────────────────────────────
    def step(self, action):
        """
        Execute one time step.

        Agent gives rudder command → MMG simulator runs →
        new state → reward computed → check if done.

        Args:
            action : rudder angle command

        Returns:
            obs        : New state observation
            reward     : Step reward
            terminated : True if goal reached or failure
            truncated  : True if max steps exceeded
            info       : Debug information dict
        """
        # Extract + clip action
        delta_c = float(np.clip(action[0], -DELTA_MAX, DELTA_MAX))

        # Simulate one step
        self.state = self.model.step(self.state, delta_c)
        self.n_steps += 1

        # Compute navigation errors
        dc    = self._cross_track_error()
        chi_e = self._course_angle_error()
        dwp   = self._distance_to_goal()

        # Reward
        reward = self._compute_reward(dc, chi_e, dwp)

        # Check termination
        terminated, truncated = self._check_done(dwp)

        # Terminal bonus on goal reached
        if terminated and dwp < self.goal_tol:
            reward += 100.0

        obs  = self._get_observation()
        info = {
            'dc'     : dc,
            'chi_e'  : np.degrees(chi_e),
            'dwp'    : dwp,
            'r'      : self.state.r,
            'delta'  : self.state.delta,
            'n_steps': self.n_steps,
        }
        return obs, reward, terminated, truncated, info

    # ── NAVIGATION CALCULATIONS ───────────────────────────────

    def _cross_track_error(self) -> float:
        """
        Cross-track error — perpendicular distance from path.

        Path = line from origin (0,0) to goal (xg, yg).
        Positive dc = ship to right of path.
        Negative dc = ship to left of path.

        Reference: Rohit et al. (2023) — Equation (19)
        """
        xi, yi = self.initial_pos
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y

        path_vec = np.array([xg - xi, yg - yi])
        path_len = np.linalg.norm(path_vec)

        if path_len < 1e-6:
            return 0.0

        v1_hat = path_vec / path_len
        v2     = np.array([xg - x, yg - y])

        dc = v2[0] * v1_hat[1] - v2[1] * v1_hat[0]
        return float(dc)

    def _course_angle_error(self) -> float:
        """
        Course angle error — angle between actual velocity
        and desired direction to goal.

        chi_e = ssa(arctan2(U_vec) - arctan2(v2))
        ssa   = smallest signed angle ∈ [-π, π]

        Reference: Rohit et al. (2023) — Equation (20)
        """
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y

        x_dot = (self.state.u * np.cos(self.state.psi)
               - self.state.v * np.sin(self.state.psi))
        y_dot = (self.state.u * np.sin(self.state.psi)
               + self.state.v * np.cos(self.state.psi))

        chi   = np.arctan2(y_dot, x_dot)
        chi_d = np.arctan2(yg - y, xg - x)

        chi_e = chi - chi_d
        chi_e = np.arctan2(np.sin(chi_e), np.cos(chi_e))
        return float(chi_e)

    def _distance_to_goal(self) -> float:
        """
        Euclidean distance to waypoint.

        Reference: Rohit et al. (2023) — Equation (22)
        """
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y
        return float(np.sqrt((xg - x)**2 + (yg - y)**2))

    # ── REWARD FUNCTION ───────────────────────────────────────

    def _compute_reward(self,
                        dc    : float,
                        chi_e : float,
                        dwp   : float) -> float:
        """
        Compute step reward from three components + proximity bonus.

        r1: Cross-track error reward
            Range [-1, +1], positive when |dc| < 3L
            Reference: Rohit et al. (2023) — Equation (23)

        r2: Course angle error reward
            Range [-0.3, +1], positive when |chi_e| < 8.5°
            Reference: Rohit et al. (2023) — Equation (24)

        r3: Distance penalty (always negative — forces quick goal)
            Reference: Rohit et al. (2023) — Equation (25)

        proximity_bonus: [v3 addition]
            Extra reward when dwp < 2.0L to guide agent
            into goal tolerance zone (0.5L).
            Range [0, +4], zero when dwp >= 2.0L
        """
        # r1 — Cross-track error
        r1 = 2.0 * np.exp(-dc**2 / 12.5) - 1.0

        # r2 — Course angle error
        r2 = 1.3 * np.exp(-10.0 * abs(chi_e)) - 0.3

        # r3 — Distance penalty
        # v3 was: -dwp/4 → range [-7, 0] — dominated reward!
        # v4 fix: -(dwp/max_dist) → range [-1, 0]
        r3 = -(dwp / self.max_dist)

        # proximity_bonus — v3: guide agent into goal zone
        # v3: dwp < 2.0L → too early, added noise
        # v4: dwp < 1.0L → focused signal near goal
        if dwp < 1.0:
            proximity_bonus = 3.0 * (1.0 - dwp)   # 0 → +3
        else:
            proximity_bonus = 0.0

        return float(r1 + r2 + r3 + proximity_bonus)

    # ── TERMINATION CONDITIONS ────────────────────────────────

    def _check_done(self, dwp: float) -> tuple:
        """
        Check episode termination conditions.

        Positive termination (success):
            Ship enters 0.5L radius around goal.
            Reference: Rohit et al. (2023) — Section 4.4.1

        Negative termination (failure):
            v1·v2 < 0 AND U·v2 < 0
            Ship has passed goal AND moving away.
            Reference: Rohit et al. (2023) — Section 4.4.1

        Truncation:
            Max steps (300) exceeded.
        """
        terminated = False
        truncated  = False

        # Positive: goal reached
        if dwp < self.goal_tol:
            terminated = True
            return terminated, truncated

        # Negative: passed goal, moving away
        xi, yi = self.initial_pos
        xg, yg = self.goal
        x,  y  = self.state.x, self.state.y

        v1 = np.array([xg - xi, yg - yi])
        v2 = np.array([xg - x,  yg - y])

        x_dot = (self.state.u * np.cos(self.state.psi)
               - self.state.v * np.sin(self.state.psi))
        y_dot = (self.state.u * np.sin(self.state.psi)
               + self.state.v * np.cos(self.state.psi))
        U_vec = np.array([x_dot, y_dot])

        cond1 = np.dot(v1, v2) < 0      # past goal line
        cond2 = np.dot(U_vec, v2) < 0   # moving away
        cond3 = dwp > 5.0     # v4: far enough to terminate 

        if cond1 and cond2 and cond3:
           terminated = True
           return terminated, truncated

        # Truncation: max steps exceeded
        if self.n_steps >= self.max_steps:
            truncated = True

        return terminated, truncated

    # ── OBSERVATION ───────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """
        Get normalized observation for RL agent.

        Returns 4 values:
            dc_norm    ∈ [-1, +1]
            chi_e_norm ∈ [-1, +1]
            dwp_norm   ∈ [ 0, +1]
            r_norm     ∈ [-1, +1]
        """
        dc    = self._cross_track_error()
        chi_e = self._course_angle_error()
        dwp   = self._distance_to_goal()
        r     = self.state.r

        dc_norm    = float(np.clip(dc    / self.dc_max,  -1.0, 1.0))
        chi_e_norm = float(np.clip(chi_e / np.pi,        -1.0, 1.0))
        dwp_norm   = float(np.clip(dwp   / self.dwp_max,  0.0, 1.0))
        r_norm     = float(np.clip(r     / self.r_max,   -1.0, 1.0))

        return np.array([dc_norm, chi_e_norm, dwp_norm, r_norm],
                        dtype=np.float32)

    # ── UTILITY ───────────────────────────────────────────────

    def get_goal(self):
        """Return current goal waypoint."""
        return self.goal

    def get_ship_state(self):
        """Return current ShipState."""
        return self.state

    def close(self):
        """Cleanup."""
        pass