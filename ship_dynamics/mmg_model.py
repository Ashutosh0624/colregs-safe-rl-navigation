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
from scipy.integrate import solve_ivp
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

    def __init__(self, rudder_inflow_fix: bool = True):
        """
        Initialize MMG model.

        All KCS ship constants are imported from
        ship_dynamics/constants.py (Tables 3-6).

        Args:
            rudder_inflow_fix: True (default) uses the standard MMG rudder
                inflow u_R = u * eps * (1 - w) * sqrt(...). False reproduces
                the training-time plant, which lacked the surge factor u
                (needed to evaluate the policy on the plant it was trained on).
        """
        self.rudder_inflow_fix = rudder_inflow_fix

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
        # ── Limit beta to valid Taylor series range ───────────
        # MMG Taylor series valid for |beta| < 30 degrees
        # Large beta = numerical artifact, not physical
        beta = float(np.clip(beta,
                             -np.radians(30),
                             +np.radians(30)))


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
        u = max(float(u), 0.05) 
        J = u * (1.0 - w) / (n * Dp)
        J  = max(J, 0.01)

        # ── Thrust Coefficient KT ────────────────────────────
        # Quadratic fit to propeller open water curve
        # KT decreases as J increases
        # Reference: Rohit et al. (2023) — Equation (8)
        KT = a0 + a1 * J + a2 * J**2
        KT = max(KT, 0.0)  

        # ── Propeller Surge Force XP ─────────────────────────
        # Net forward thrust after accounting for:
        # (1-t) → thrust deduction due to hull interaction
        # Reference: Rohit et al. (2023) — Equation (7)
        from ship_dynamics.constants import dem, L
        XP = (2.0 * (1.0 - t) * KT * Dp**4 * n**2
              * (L / dem))

        return float(XP)

    def rudder_forces(self,
                      u: float,
                      v: float,
                      r: float,
                      delta: float) -> tuple:
        """
        Compute rudder hydrodynamic forces and yaw moment.

        Rudder acts as an underwater wing — generates lift
        force (FN) that steers the ship.

        Reference: Rohit et al. (2023) — Equations (10)-(13)
                   Table 6 — Rudder parameters

        Args:
            u     : Surge velocity (non-dim)
            v     : Sway velocity (non-dim)
            r     : Yaw rate (non-dim)
            delta : Actual rudder angle (degrees)

        Returns:
            XR : Rudder surge force  (non-dim)
            YR : Rudder sway force   (non-dim)
            NR : Rudder yaw moment   (non-dim)
        """
        # ── Convert rudder angle to radians ──────────────────
        delta_rad = np.radians(delta)

        # ── Step 1: Flow Straightening Factor gammaR ─────────
        # Accounts for asymmetric flow due to single propeller
        # Starboard and port have different values
        if delta >= 0:
            gammaR = gammaR_stbd   # starboard rudder
        else:
            gammaR = gammaR_port   # port rudder

        # ── Step 2: Rudder Inflow Velocities ─────────────────
        # vR — lateral component of flow at rudder
        # Equation (13) — Rohit et al. 2023
        vR = gammaR * (v + r * lR)

        # uR — longitudinal component of flow at rudder
        # Propeller accelerates flow behind it
        # Equation (13) — Rohit et al. 2023
        u_safe = max(u, 0.01) 
        J  = u * (1.0 - w) / (n * Dp)  # advance coefficient
        KT = a0 + a1 * J + a2 * J**2   # thrust coefficient
        KT = max(KT, 0.0)

        # Propeller slipstream factor
        # sqrt term = flow acceleration due to propeller
        # Protect J² in denominator
        J_safe = max(abs(J), 0.1)  # increased from 0.05

        # Propeller slipstream
        inner = 1.0 + 8.0 * KT / (np.pi * J_safe**2)
        inner = max(inner, 0.0)
        prop_term  = np.sqrt(inner)
        slipstream = eta * (1.0 + kappa * (prop_term - 1.0))**2
        slipstream = max(slipstream, 0.0)

        u_factor = u if self.rudder_inflow_fix else 1.0
        uR = u_factor * epsilon * (1.0 - w) * np.sqrt(
            slipstream + (1.0 - eta)
        )

        # ── CRITICAL FIX — Clip uR ───────────────────────────
        # uR should not exceed ship design speed
        uR = float(np.clip(uR, 0.0, 2.0))

        # ── Total inflow speed ────────────────────────────────
        UR = np.sqrt(uR**2 + vR**2)

        # ── CRITICAL FIX — Clip UR ───────────────────────────
        UR = float(np.clip(UR, 0.0, 2.0))

        # ── Step 4: Effective Inflow Angle alpha_R ────────────
        # Angle of attack of water flow on rudder
        # Equation (11) — Rohit et al. 2023
        alpha_R = delta_rad - np.arctan2(vR, uR)

        # ── Step 5: Rudder Lift Gradient f_alpha ─────────────
        # Function of rudder aspect ratio lambda
        # Equation (12) — Rohit et al. 2023
        f_alpha = 6.13 * lam / (2.25 + lam)

        # ── Step 6: Normal Rudder Force FN ───────────────────
        # Lift force perpendicular to inflow direction
        # Equation (11) — Rohit et al. 2023
        FN = AR_Ldem * f_alpha * UR**2 * np.sin(alpha_R)

        # ── Step 7: Force Components ──────────────────────────
        # Equation (10) — Rohit et al. 2023
        XR = -(1.0 - tR) * FN * np.sin(delta_rad)
        YR = -(1.0 + aH) * FN * np.cos(delta_rad)

        # NR sign fix — lever arm is negative
        # (xR + aH*xH) is negative → net sign correct
        lever_arm = xR + aH * xH   # = -0.657
        NR = -lever_arm * FN * np.cos(delta_rad)

        return XR, YR, NR

    def rudder_dynamics(self,
                        delta: float,
                        delta_c: float,
                        dt: float = DT) -> float:
        """
        Compute actual rudder angle after applying dynamics.

        Rudder cannot change instantaneously — governed by
        first-order system with rate limiting.

        First-order equation:
            TR * d(delta)/dt + delta = delta_c

        Discrete form:
            delta_dot = (delta_c - delta) / TR
            delta_dot = clip(delta_dot, -max_rate, +max_rate)
            delta_new = delta + delta_dot * dt

        Reference: Rohit et al. (2023) — Equations (14), (15)

        Args:
            delta   : Current actual rudder angle (degrees)
            delta_c : Commanded rudder angle (degrees)
            dt      : Time step (non-dim, default=DT=0.3)

        Returns:
            delta_new : Updated actual rudder angle (degrees)
        """
        # ── Commanded rate of change ──────────────────────────
        # How fast rudder WANTS to move
        delta_dot = (delta_c - delta) / TR

        # ── Rate limiting ─────────────────────────────────────
        # Rudder cannot move faster than DELTA_DOT_MAX
        # Equation (15) — Rohit et al. 2023
        delta_dot = np.clip(delta_dot,
                            -DELTA_DOT_MAX,
                            +DELTA_DOT_MAX)

        # ── Integrate ─────────────────────────────────────────
        # Euler integration — simple, sufficient for rudder
        delta_new = delta + delta_dot * dt

        # ── Angle limiting ────────────────────────────────────
        # Physical rudder cannot exceed ±35 degrees
        delta_new = np.clip(delta_new,
                            -DELTA_MAX,
                            +DELTA_MAX)

        return float(delta_new)

    def equations_of_motion(self,
                             state: ShipState,
                             XH: float, YH: float, NH: float,
                             XP: float,
                             XR: float, YR: float, NR: float
                             ) -> tuple:
        """
        Compute accelerations from Newton's equations of motion.

        3-DOF nonlinear equations (non-dimensional form):
            (m + mx)*u_dot = X + m*v*r + m*xG*r²
            (m + my)*v_dot + m*xG*r_dot = Y - m*u*r
            (Izz+Jzz)*r_dot + m*xG*v_dot = N - m*xG*u*r

        Sway and yaw are coupled — solved simultaneously
        using matrix inversion.

        Reference: Rohit et al. (2023) — Equations (3), (4)

        Args:
            state : Current ShipState
            XH, YH, NH : Hull forces and moment
            XP         : Propeller thrust
            XR, YR, NR : Rudder forces and moment

        Returns:
            u_dot : Surge acceleration
            v_dot : Sway acceleration
            r_dot : Yaw angular acceleration
        """
        # ── Total external forces ─────────────────────────────
        # Equation (5) — Rohit et al. 2023
        X = XH + XP + XR   # Total surge force
        Y = YH + YR         # Total sway force
        N = NH + NR         # Total yaw moment

        # ── Surge acceleration ────────────────────────────────
        # Decoupled — solve directly
        # (m + mx)*u_dot = X + m*v*r + m*xG*r²
        u_dot = (X
                 + m * state.v * state.r
                 + m * xG * state.r**2) / (m + mx)

        # ── Sway + Yaw — Coupled system ───────────────────────
        # (m + my)*v_dot + m*xG*r_dot = Y - m*u*r
        # m*xG*v_dot + (Izz+Jzz)*r_dot = N - m*xG*u*r
        #
        # Matrix form: A * [v_dot, r_dot]^T = b
        #
        # A = [[m+my,    m*xG  ],
        #      [m*xG,  Izz+Jzz]]
        #
        # b = [Y - m*u*r,
        #      N - m*xG*u*r]

        # Mass matrix A
        A = np.array([
            [m + my,       m * xG      ],
            [m * xG,   Izz + Jzz       ]
        ])

        # Right hand side b
        b = np.array([
            Y - m * state.u * state.r,
            N - m * xG * state.u * state.r
        ])

        # Solve: [v_dot, r_dot] = A_inv * b
        solution = np.linalg.solve(A, b)
        v_dot = solution[0]
        r_dot = solution[1]

        return float(u_dot), float(v_dot), float(r_dot)

    def _compute_derivatives(self,
                              state: ShipState,
                              delta_c: float) -> np.ndarray:
        """
        Compute state derivatives at given state.

        Internal helper for RK4 integration.
        Computes [u_dot, v_dot, r_dot, x_dot, y_dot, psi_dot]

        Args:
            state   : Current ship state
            delta_c : Commanded rudder angle (degrees)

        Returns:
            derivatives : np.ndarray shape (6,)
                         [u_dot, v_dot, r_dot,
                          x_dot, y_dot, psi_dot]
        """
        # Prevent numerical explosion in intermediate RK4 steps
        u_safe = float(np.clip(state.u, 0.01, 3.0))
        v_safe = float(np.clip(state.v, -2.0,  2.0))
        r_safe = float(np.clip(state.r, -2.0,  2.0))
        # ── Forces ───────────────────────────────────────────
        XH, YH, NH = self.hull_forces(u_safe, v_safe, r_safe)
        XP          = self.propeller_force(u_safe)
        XR, YR, NR  = self.rudder_forces(
            u_safe, v_safe, r_safe, state.delta
        )

        # ── Accelerations ─────────────────────────────────────
        # Create safe state for equations
        safe_state = ShipState(
            u=u_safe, v=v_safe, r=r_safe,
            x=state.x, y=state.y,
            psi=state.psi, delta=state.delta
        )
        u_dot, v_dot, r_dot = self.equations_of_motion(
            safe_state, XH, YH, NH, XP, XR, YR, NR
        )

        # ── Kinematics — BCS to GCS ───────────────────────────
        # Position update in global coordinate system
        # Equation (1) — Rohit et al. 2023
        # [x_dot]   [cos(psi)  -sin(psi)] [u]
        # [y_dot] = [sin(psi)   cos(psi)] [v]
       # ── Clip accelerations ────────────────────────────────
        u_dot = float(np.clip(u_dot, -2.0, 2.0))
        v_dot = float(np.clip(v_dot, -5.0, 5.0))
        r_dot = float(np.clip(r_dot, -5.0, 5.0))

        # ── Kinematics ────────────────────────────────────────
        x_dot   = (u_safe * np.cos(state.psi)
                 - v_safe * np.sin(state.psi))
        y_dot   = (u_safe * np.sin(state.psi)
                 + v_safe * np.cos(state.psi))
        psi_dot = r_safe

        return np.array([
            u_dot, v_dot, r_dot,
            x_dot, y_dot, psi_dot
        ])

    def rk4_step(self,
                 state: ShipState,
                 delta_c: float,
                 dt: float = DT) -> ShipState:
        """
        Advance ship state by one time step using RK4.

        Runge-Kutta 4th order integration — more accurate
        than Euler method. Uses 4 intermediate evaluations.

        Reference: Rohit et al. (2023) — Section 2
                   (implicit in 'Runge-Kutta implicit solver')

        Args:
            state   : Current ship state
            delta_c : Commanded rudder angle (degrees)
            dt      : Time step (non-dim, default=DT=0.3)

        Returns:
            next_state : Updated ShipState after dt
        """
        # ── State as array for arithmetic ─────────────────────
        # [u, v, r, x, y, psi] — 6 elements
        # Note: delta handled separately via rudder_dynamics
        s = np.array([
            state.u, state.v, state.r,
            state.x, state.y, state.psi
        ])

        def make_state(arr, delta):
            """Helper — create ShipState, protect u >= 0."""
            return ShipState(
                u=max(float(arr[0]), 0.0),  # u never negative
                v=float(arr[1]),
                r=float(arr[2]),
                x=float(arr[3]),
                y=float(arr[4]),
                psi=float(arr[5]),
                delta=delta
            )

        # ── RK4 Four Stages ────────────────────────────────────
        # k1 — derivative at current state
        k1 = self._compute_derivatives(state, delta_c)

        # k2 — derivative at midpoint using k1
        s2 = s + 0.5 * dt * k1
        k2 = self._compute_derivatives(
            make_state(s2, state.delta), delta_c
        )

        # k3 — derivative at midpoint using k2
        s3 = s + 0.5 * dt * k2
        k3 = self._compute_derivatives(
            make_state(s3, state.delta), delta_c
        )

        # k4 — derivative at endpoint using k3
        s4 = s + dt * k3
        k4 = self._compute_derivatives(
            make_state(s4, state.delta), delta_c
        )

        # ── Weighted Average ───────────────────────────────────
        # RK4 formula: (k1 + 2*k2 + 2*k3 + k4) / 6
        s_new = s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # ── Update Rudder via Dynamics ─────────────────────────
        # Separate from RK4 — first order system
        delta_new = self.rudder_dynamics(state.delta, delta_c, dt)

        # ── Normalize heading angle ────────────────────────────
        # Keep psi in [-pi, pi]
        psi_new = np.arctan2(
            np.sin(s_new[5]), np.cos(s_new[5])
        )

        return ShipState(
            u=max(float(s_new[0]), 0.0),  # u never negative
            v=float(s_new[1]),
            r=float(s_new[2]),
            x=float(s_new[3]),
            y=float(s_new[4]),
            psi=float(psi_new),
            delta=float(delta_new)
        )

    def step(self,
             state: ShipState,
             delta_c: float,
             dt: float = DT) -> ShipState:
        """
        Main simulation step using implicit Radau solver.
        Radau = implicit method — stable for stiff ship dynamics.
        Same category as Rohit et al. 'Runge-Kutta implicit solver'.

        Reference: Rohit et al. (2023) — Section 2

        Args:
            state   : Current ShipState
            delta_c : Commanded rudder angle (degrees)
            dt      : Time step (non-dim, default=DT=0.3)

        Returns:
            next_state : Updated ShipState after dt
        """
        delta_c = float(np.clip(delta_c, -DELTA_MAX, DELTA_MAX))

        # ── Initial state vector ──────────────────────────────
        y0 = np.array([
            state.u, state.v, state.r,
            state.x, state.y, state.psi
        ])

        def ode_func(t, y):
            """ODE function for scipy Radau solver."""
            s = ShipState(
                u=max(float(y[0]), 0.0),
                v=float(y[1]),
                r=float(y[2]),
                x=float(y[3]),
                y=float(y[4]),
                psi=float(y[5]),
                delta=state.delta
            )
            return self._compute_derivatives(s, delta_c)

        # ── Implicit Radau integration ────────────────────────
        sol = solve_ivp(
            ode_func,
            t_span=(0.0, dt),
            y0=y0,
            method='Radau',
            rtol=1e-4,
            atol=1e-6,
            dense_output=False
        )

        y_new = sol.y[:, -1]

        # ── Update rudder separately ──────────────────────────
        delta_new = self.rudder_dynamics(state.delta, delta_c, dt)

        # ── Normalize heading ─────────────────────────────────
        psi_new = np.arctan2(np.sin(y_new[5]), np.cos(y_new[5]))

        return ShipState(
            u=max(float(y_new[0]), 0.3),  # minimum 10% design speed
            v=float(y_new[1]),
            r=float(y_new[2]),
            x=float(y_new[3]),
            y=float(y_new[4]),
            psi=float(psi_new),
            delta=float(delta_new)
        )



    