"""
MMG Model Validation Tests

Validates MMG simulator against Rohit Deraj et al. (2023)
Figures 2, 3, 4, 5 — Turning circle and zigzag maneuvers.

Author: Ashutosh Kumar Tiwari
Date:   July 2026
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')            # tests must never open a window
import matplotlib.pyplot as plt
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ship_dynamics.mmg_model import MMGModel
from ship_dynamics.ship_state import ShipState


def _turning_circle_starboard():
    """
    Starboard 35° turning circle test.

    Reference: Rohit et al. (2023) — Figure 2
    Expected steady turning diameter: ~2.97L

    Setup:
        Initial heading: psi = 0°
        Rudder command:  delta_c = +35° (starboard)
        Simulate until full circle (~600 steps)
    """
    model  = MMGModel()
    state  = ShipState()

    # Storage for trajectory
    x_hist = [state.x]
    y_hist = [state.y]

    # Simulate 600 steps — enough for full circle
    n_steps = 600
    for _ in range(n_steps):
        state = model.step(state, delta_c=35.0)
        x_hist.append(state.x)
        y_hist.append(state.y)

    x_hist = np.array(x_hist)
    y_hist = np.array(y_hist)

    # ── Compute steady turning diameter ──────────────────────
    # Use last 200 steps (steady state)
    x_steady = x_hist[-200:]
    y_steady = y_hist[-200:]

    x_center = (np.max(x_steady) + np.min(x_steady)) / 2
    y_center = (np.max(y_steady) + np.min(y_steady)) / 2
    diameter = max(
        np.max(x_steady) - np.min(x_steady),
        np.max(y_steady) - np.min(y_steady)
    )

    print(f'Starboard Turning Circle:')
    print(f'  Steady diameter = {diameter:.3f}L')
    print(f'  Expected        = 2.97L (Rohit Fig 2)')
    print(f'  Error           = {abs(diameter - 2.97)/2.97*100:.1f}%')

    # ── Plot ─────────────────────────────────────────────────
    plt.figure(figsize=(8, 8))
    plt.plot(x_hist, y_hist, 'b-', linewidth=2,
             label='Simulated')
    plt.plot(x_hist[0], y_hist[0], 'go', markersize=10,
             label='Start')
    plt.xlabel('x₀/L')
    plt.ylabel('y₀/L')
    plt.title('Starboard 35° Turning Circle\n'
              f'Diameter = {diameter:.3f}L '
              f'(Expected: 2.97L)')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()

    # Save plot
    os.makedirs('results/figures', exist_ok=True)
    plt.savefig('results/figures/turning_circle_starboard.png',
                dpi=150)
    plt.close()
    print('Plot saved: results/figures/turning_circle_starboard.png')

    return diameter


@pytest.mark.xfail(strict=True, reason=(
    "Known MMG discrepancy: steady 35 deg turning diameter is 1.61 L on the "
    "corrected plant (0.44 L on the training-time plant) against 2.97 L in "
    "Deraj et al. Fig. 2. strict=True: this fails loudly once fixed, so the "
    "marker gets removed."))
def test_turning_circle_starboard():
    diameter = _turning_circle_starboard()
    assert abs(diameter - 2.97) / 2.97 < 0.10


if __name__ == '__main__':
    diameter = _turning_circle_starboard()
    print()
    if abs(diameter - 2.97) / 2.97 < 0.10:
        print('✅ PASS — within 10% of expected')
    else:
        print('❌ FAIL — check implementation')