"""
Ship State — KCS (KRISO Container Ship)
Non-dimensional state representation (Prime-II system)

Reference:
    Rohit Deraj et al. (2023) — Section 2, Equation (1)
    NTNU / IIT Madras.

    Fossen, T.I. (1999).
    "Guidance and control of ocean vehicles."

Author: Ashutosh Kumar Tiwari
Date:   24th July 2026
"""

import numpy as np


class ShipState:
    """
    Complete state of KCS ship at a given time instant.

    All values are NON-DIMENSIONAL (Prime-II system).

    Non-dimensionalization factors:
        Length   : L   = 230.0 m
        Velocity : U   = 12.347 m/s (design speed)
        Time     : L/U = 18.63 s per non-dim unit

    State variables (Rohit et al. 2023 — Section 2):
        u     : Surge velocity  (positive = forward)
        v     : Sway velocity   (positive = starboard)
        r     : Yaw rate        (positive = turning starboard)
        x     : X position in GCS (in ship lengths L)
        y     : Y position in GCS (in ship lengths L)
        psi   : Heading angle   (radians, 0 = East/positive X)
        delta : Actual rudder angle (degrees)
    """

    def __init__(self,
                 u:     float = 1.0,
                 v:     float = 0.0,
                 r:     float = 0.0,
                 x:     float = 0.0,
                 y:     float = 0.0,
                 psi:   float = 0.0,
                 delta: float = 0.0):
        """
        Initialize ship state.

        Args:
            u     : Surge velocity (default=1.0 = design speed)
            v     : Sway velocity (default=0.0)
            r     : Yaw rate (default=0.0)
            x     : X position in GCS (default=0.0)
            y     : Y position in GCS (default=0.0)
            psi   : Heading angle in radians (default=0.0)
            delta : Rudder angle in degrees (default=0.0)
        """
        self.u     = float(u)
        self.v     = float(v)
        self.r     = float(r)
        self.x     = float(x)
        self.y     = float(y)
        self.psi   = float(psi)
        self.delta = float(delta)

    # ── Derived Properties ───────────────────────────────────────

    @property
    def speed(self) -> float:
        """
        Total speed magnitude.
        U = sqrt(u² + v²)
        """
        return float(np.sqrt(self.u**2 + self.v**2))

    @property
    def drift_angle(self) -> float:
        """
        Drift angle beta (radians).
        Angle between ship heading and actual velocity vector.
        beta = arctan(-v / u)

        beta = 0   → ship going exactly where it is pointing
        beta != 0  → ship drifting sideways (wind/current)
        """
        return float(np.arctan2(-self.v, self.u))

    @property
    def heading_deg(self) -> float:
        """Heading angle in degrees — for display only."""
        return float(np.degrees(self.psi))

    @property
    def drift_angle_deg(self) -> float:
        """Drift angle in degrees — for display only."""
        return float(np.degrees(self.drift_angle))

    # ── Conversion Utilities ─────────────────────────────────────

    def to_array(self) -> np.ndarray:
        """
        Convert state to numpy array for RL agent input.

        Returns:
            np.ndarray: [u, v, r, x, y, psi, delta] shape (7,)
        """
        return np.array([
            self.u,
            self.v,
            self.r,
            self.x,
            self.y,
            self.psi,
            self.delta
        ], dtype=np.float32)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'ShipState':
        """
        Create ShipState from numpy array.

        Args:
            arr: numpy array [u, v, r, x, y, psi, delta]

        Returns:
            ShipState instance
        """
        if len(arr) != 7:
            raise ValueError(
                f"Expected array of length 7, got {len(arr)}"
            )
        return cls(
            u=float(arr[0]),
            v=float(arr[1]),
            r=float(arr[2]),
            x=float(arr[3]),
            y=float(arr[4]),
            psi=float(arr[5]),
            delta=float(arr[6])
        )

    def copy(self) -> 'ShipState':
        """Return a copy of current state."""
        return ShipState(
            u=self.u,
            v=self.v,
            r=self.r,
            x=self.x,
            y=self.y,
            psi=self.psi,
            delta=self.delta
        )

    # ── Display ──────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"ShipState(\n"
            f"  velocity : u={self.u:.4f}, "
            f"v={self.v:.4f}, "
            f"r={self.r:.5f}\n"
            f"  position : x={self.x:.3f}L, "
            f"y={self.y:.3f}L\n"
            f"  heading  : psi={self.heading_deg:.2f} deg\n"
            f"  rudder   : delta={self.delta:.2f} deg\n"
            f"  speed    : U={self.speed:.4f}\n"
            f"  drift    : beta={self.drift_angle_deg:.3f} deg\n"
            f")"
        )

    def __eq__(self, other: 'ShipState') -> bool:
        """Check equality — useful for testing."""
        if not isinstance(other, ShipState):
            return False
        return np.allclose(
            self.to_array(),
            other.to_array(),
            atol=1e-6
        )