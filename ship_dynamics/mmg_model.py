"""
MMG Ship Dynamics Model — KCS (KRISO Container Ship)

Implements the MMG (Maneuvering Modelling Group) standard
method for 3-DOF ship maneuvering simulation.

Degrees of Freedom:
    Surge (u) : forward/backward motion
    Sway  (v) : sideways motion
    Yaw   (r) : rotational motion

Physics equations from:
    Yasukawa, H., Yoshimura, Y. (2015).
    "Introduction of MMG standard method for ship
    maneuvering predictions."
    Journal of Marine Science and Technology, 20, 37-52.

Implementation reference:
    Rohit Deraj et al. (2023) — Equations (3) to (15)
    NTNU / IIT Madras.

Author: Ashutosh Kumar Tiwari
Date:   24th July 2026
"""


import numpy as np
from ship_dynamics.constants import (
    # Mass terms — Table 3
    m, mx, my, Jzz, Izz, xG,
    # Hull coefficients — Table 4
    X0, Xbb, Xbr_my, Xrr, Xbbbb,
    Yb, Yr_mx, Ybbb, Ybbr, Ybrr, Yrrr,
    Nb, Nr, Nbbb, Nbbr, Nbrr, Nrrr,
    # Propeller — Table 5
    t, Dp, n, w, a0, a1, a2,
    # Rudder — Table 6
    AR_Ldem, tR, aH, xH, xR, lR,
    gammaR_stbd, gammaR_port,
    kappa, epsilon, lam, eta,
    # Dynamics
    TR, DELTA_DOT_MAX, DELTA_MAX, DT
)
from ship_dynamics.ship_state import ShipState


class MMGModel:
    """
    MMG 3-DOF Nonlinear Ship Dynamics Simulator.

    Computes ship motion by:
        1. Computing forces (hull + propeller + rudder)
        2. Solving Newton's equations of motion
        3. Integrating using RK4 method
        4. Updating position in global coordinate system

    All quantities non-dimensional (Prime-II system).

    Example:
        model = MMGModel()
        state = ShipState()
        next_state = model.step(state, delta_c=10.0)
    """

    def __init__(self):
        """
        Initialize MMG model.

        All KCS ship constants are imported from
        ship_dynamics/constants.py (Tables 3-6).
        No additional parameters required.
        """
        pass

    def hull_forces(self,
                    u: float,
                    v: float,
                    r: float) -> tuple:
        """
        Compute hull hydrodynamic forces and yaw moment.

        Hull forces represent the resistance and
        hydrodynamic effects of water on ship body.
        Modeled as Taylor series expansion in drift
        angle (beta) and yaw rate (r).

        Reference: Rohit et al. (2023) — Equation (6)
                   Yoshimura & Masumoto (2012) — Table 4

        Args:
            u : Surge velocity (non-dim, positive = forward)
            v : Sway velocity  (non-dim, positive = starboard)
            r : Yaw rate       (non-dim, positive = stbd turn)

        Returns:
            XH : Hull surge force  (non-dim, usually negative)
            YH : Hull sway force   (non-dim)
            NH : Hull yaw moment   (non-dim)
        """
        # ── Drift Angle ──────────────────────────────────────
        # Angle between ship heading and velocity vector
        # beta = 0 → going straight
        # beta ≠ 0 → drifting sideways
        beta = np.arctan2(-v, u)

        # ── Surge Force XH ───────────────────────────────────
        # Water resistance in forward direction
        # Always negative — opposes forward motion
        XH = (X0     * u**2
            + Xbb    * beta**2
            + Xbr_my * beta * r
            + Xrr    * r**2
            + Xbbbb  * beta**4)

        # ── Sway Force YH ────────────────────────────────────
        # Sideways water force
        # Nonzero when ship drifts or turns
        YH = (Yb    * beta
            + Yr_mx * r
            + Ybbb  * beta**3
            + Ybbr  * beta**2 * r
            + Ybrr  * beta    * r**2
            + Yrrr  * r**3)

        # ── Yaw Moment NH ────────────────────────────────────
        # Rotational water force
        # Nr is negative → damping (resists rotation)
        NH = (Nb    * beta
            + Nr    * r
            + Nbbb  * beta**3
            + Nbbr  * beta**2 * r
            + Nbrr  * beta    * r**2
            + Nrrr  * r**3)

        return XH, YH, NH

    def propeller_force(self,
                        u: float) -> float:
        """
        Compute propeller thrust force in surge direction.

        Propeller provides forward thrust only.
        No direct sway or yaw contribution.

        Reference: Rohit et al. (2023) — Equations (7), (8), (9)
                   Table 5 — Propeller parameters

        Args:
            u : Surge velocity (non-dim)

        Returns:
            XP : Propeller surge thrust (non-dim, positive)
        """
        # ── Advance Coefficient J ────────────────────────────
        # Ratio of ship speed to propeller tip speed
        # Measures how efficiently propeller works
        # J = 0 → maximum thrust (ship stationary)
        # J → large → efficiency decreases
        J = u * (1.0 - w) / (n * Dp)

        # ── Thrust Coefficient KT ────────────────────────────
        # Quadratic fit to propeller open water curve
        # KT decreases as J increases
        # Reference: Rohit et al. (2023) — Equation (8)
        KT = a0 + a1 * J + a2 * J**2

        # ── Propeller Surge Force XP ─────────────────────────
        # Net forward thrust after accounting for:
        # (1-t) → thrust deduction due to hull interaction
        # Reference: Rohit et al. (2023) — Equation (7)
        from ship_dynamics.constants import dem, L
        XP = (2.0 * (1.0 - t) * KT * Dp**4 * n**2
              * (L / dem))

        return XP
