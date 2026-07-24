"""
KCS Ship Constants — Non-dimensional Parameters.

Hydrodynamic coefficients sourced from:

Primary reference (Tables 3-6):
    Rohit Deraj, R.S. Sanjeev Kumar, Md Shadab Alam,
    Abhilash Somayajula.
    "Deep Reinforcement Learning Based Controller
    for Ship Navigation." 2023.
    NTNU / IIT Madras. Preprint — Elsevier.

Original experimental source:
    Yoshimura, Y., Masumoto, Y. (2012).
    "Hydrodynamic force database with medium high
    speed merchant ships including fishing vessels
    and investigation into a manoeuvring prediction
    method."
    Journal of the Japan Society of Naval Architects
    and Ocean Engineers, 14, 63-73.
    
Non-dimensionalization system:
    Fossen, T.I. (1999).
    "Guidance and control of ocean vehicles."
    University of Trondheim, Norway.

Tables referenced:
    Table 1 : Physical parameters (dimensional)
    Table 2 : Non-dimensionalization scale factors
    Table 3 : Mass and added mass terms
    Table 4 : Hull hydrodynamic coefficients
    Table 5 : Propeller parameters
    Table 6 : Rudder force parameters
    Table 7 : Simulation parameters (DT, MAX_STEPS)
              Full RL hyperparameters in agents/hyperparameters.py

Note: All coefficients are publicly available and
      have been validated against SIMMAN 2021
      workshop experimental data.

Author: Ashutosh Kumar Tiwari
Date:   24th July 2026
"""

import numpy as np 

# -------------------------------------------------------------------------------
# Table 1 - physical parameters (Dimensional)
# Reference length and speed for non-dimensionalization
# -------------------------------------------------------------------------------
L = 233.0         # Ship length between perpendiculars (m)
U = 12.347        # Design speed (m/s) ~ 24 knots
dem = 10.8        # Draft moulded (m)
B = 32.2          # Beam (m)
rho = 1025.0      # Seawater density (kg/m³)


# -------------------------------------------------------------------------------
# Table 2 - Non dimensionalization Scale Factors (Prime II)
# All simulation quantities are divided by these factors
# -------------------------------------------------------------------------------
TIME_SCALE = L / U                           # 18.63 s per non-dim unit
MASS_SCALE = 0.5 * rho * L**2 * dem        # kg
FORCE_SCALE  = 0.5 * rho * U**2 * L * dem   # N
MOMENT_SCALE = 0.5 * rho * U**2 * L**2 * dem  # N·m

# -------------------------------------------------------------------------------
# TABLE 3 — Mass and Added Mass Terms (Non-dimensional)
# Added mass = virtual mass of water moving with ship
# -------------------------------------------------------------------------------
m   = 0.182280  # Ship mass
mx  = 0.006269  # Surge added mass
my  = 0.155164  # Sway added mass
Jzz = 0.009268  # Yaw added mass moment of inertia
Izz = 0.011432  # Yaw mass moment of inertia
xG  = -3.408 / L  # Longitudinal center of gravity (non-dim)

# -------------------------------------------------------------------------------
# TABLE 4 — Hull Hydrodynamic Coefficients (Non-dimensional)
# Taylor series expansion coefficients for hull forces
# -------------------------------------------------------------------------------
# Surge force coefficients (X direction — forward/backward)
X0     = -0.0167   # Resistance at design speed
Xbb    = -0.0549   # Drift angle squared term
Xbr_my = -0.1084   # Combined (Xbr - my) term
Xrr    = -0.0120   # Yaw rate squared term
Xbbbb  = -0.0417   # Drift angle fourth power term

# Sway force coefficients (Y direction — sideways)
Yb    =  0.2252    # Linear drift angle term
Yr_mx =  0.0398    # Combined (Yr - mx) term
Ybbb  =  1.7179    # Cubic drift angle term
Ybbr  = -0.4832    # Drift squared × yaw rate term
Ybrr  =  0.8341    # Drift × yaw rate squared term
Yrrr  = -0.0050    # Cubic yaw rate term

# Yaw moment coefficients (N — rotation)
Nb    =  0.1111    # Linear drift angle term
Nr    = -0.0465    # Linear yaw rate term
Nbbb  =  0.1752    # Cubic drift angle term
Nbbr  = -0.6168    # Drift squared × yaw rate term
Nbrr  =  0.0512    # Drift × yaw rate squared term
Nrrr  = -0.0387    # Cubic yaw rate term

# -------------------------------------------------------------------------------
# TABLE 5 — Propeller Parameters (Non-dimensional)
# -------------------------------------------------------------------------------
t  = 0.207    # Thrust deduction factor
Dp = 0.03435  # Propeller diameter (non-dim)
n  = 35.86    # Propeller revolution rate (non-dim)
w  = 0.355    # Effective wake fraction
a0 =  0.5228  # KT thrust coefficient — constant
a1 = -0.4390  # KT thrust coefficient — linear
a2 = -0.0609  # KT thrust coefficient — quadratic

# -------------------------------------------------------------------------------
# TABLE 6 — Rudder Force Parameters (Non-dimensional)
# -------------------------------------------------------------------------------
AR_Ldem     = 0.0182  # Rudder area / (L × dem)
tR          = 0.258   # Steering resistance deduction factor
aH          = 0.361   # Rudder force increase factor
xH          = -0.436  # Longitudinal pos of additional lateral force
xR          = -0.5    # Rudder position wrt midship (non-dim)
lR          = -0.755  # Flow straightening correction to yaw rate
gammaR_stbd =  0.492  # Flow straightening factor — starboard
gammaR_port =  0.338  # Flow straightening factor — port
kappa       =  0.633  # Experimental constant for rudder inflow
epsilon     =  0.956  # Wake fraction ratio (propeller/rudder)
lam         =  2.164  # Rudder aspect ratio (lambda)
eta         =  0.7979 # Propeller diameter / rudder height ratio

# -------------------------------------------------------------------------------
# RUDDER DYNAMICS
# First-order system — rudder cannot change instantaneously
# -------------------------------------------------------------------------------
TR            = 1.0   # Rudder time constant (non-dim)
DELTA_DOT_MAX = 5.0   # Maximum rudder rate (deg/non-dim-time)
DELTA_MAX     = 35.0  # Maximum rudder angle (degrees)

# -------------------------------------------------------------------------------
# SIMULATION PARAMETERS
# Source: Rohit Deraj et al. 2023 — Table 7 (partial)
# Note: Full RL hyperparameters in agents/hyperparameters.py
# -------------------------------------------------------------------------------
DT        = 0.3   # Time step (non-dimensional) — Rohit Table 7
MAX_STEPS = 160   # Maximum steps per episode — Rohit Table 7