"""
Intruder Vessel Model — COLREGS Environment

Simple constant-velocity vessel for collision avoidance training.

Author: Ashutosh Kumar Tiwari
Date:   26th July 2026
"""

import numpy as np
from ship_dynamics.constants import DT


class IntruderVessel:
    """Simple constant-velocity intruder vessel."""

    SAFETY_RADIUS   = 2.0
    COLLISION_RADIUS = 0.5

    def __init__(self, x, y, psi, u=0.8):
        self.x   = float(x)
        self.y   = float(y)
        self.psi = float(psi)
        self.u   = float(np.clip(u, 0.3, 1.5))
        self.x0  = self.x
        self.y0  = self.y

    def step(self, dt=DT):
        self.x += self.u * np.cos(self.psi) * dt
        self.y += self.u * np.sin(self.psi) * dt

    def get_position(self):
        return (self.x, self.y)

    def get_state(self):
        return {'x': self.x, 'y': self.y, 'psi': self.psi, 'u': self.u}

    def distance_to(self, x, y):
        return float(np.sqrt((self.x - x)**2 + (self.y - y)**2))

    def relative_bearing_from(self, own_x, own_y, own_psi):
        dx = self.x - own_x
        dy = self.y - own_y
        abs_bearing = np.arctan2(dy, dx)
        rel_bearing = abs_bearing - own_psi
        return float(np.arctan2(np.sin(rel_bearing), np.cos(rel_bearing)))

    def colregs_situation(self, own_x, own_y, own_psi):
        dist    = self.distance_to(own_x, own_y)
        bearing = self.relative_bearing_from(own_x, own_y, own_psi)

        if dist < self.COLLISION_RADIUS:
            return 'COLLISION'
        if dist > 5.0:
            return 'SAFE'

        bearing_deg = np.degrees(abs(bearing))

        if bearing_deg < 15.0:
            return 'HEAD_ON'
        if bearing_deg > 112.5:
            return 'OVERTAKING'
        if bearing > 0:
            return 'CROSSING'
        return 'SAFE'

    @classmethod
    def random_encounter(cls, own_x, own_y, own_psi,
                         encounter_type='random', np_random=None):
        rng  = np_random if np_random is not None else np.random
        dist = rng.uniform(8.0, 15.0)

        if encounter_type == 'head_on':
            ix   = own_x + dist * np.cos(own_psi)
            iy   = own_y + dist * np.sin(own_psi)
            ipsi = own_psi + np.pi + rng.uniform(-np.radians(10),
                                                  +np.radians(10))
        elif encounter_type == 'crossing':
            angle = own_psi + rng.uniform(np.radians(30), np.radians(80))
            ix    = own_x + dist * np.cos(angle)
            iy    = own_y + dist * np.sin(angle)
            ipsi  = own_psi + rng.uniform(-np.radians(30), +np.radians(30))
        elif encounter_type == 'overtaking':
            angle = own_psi + np.pi + rng.uniform(-np.radians(30),
                                                   +np.radians(30))
            ix    = own_x + dist * np.cos(angle)
            iy    = own_y + dist * np.sin(angle)
            ipsi  = own_psi + rng.uniform(-np.radians(15), +np.radians(15))
        else:
            angle = rng.uniform(0, 2 * np.pi)
            ix    = own_x + dist * np.cos(angle)
            iy    = own_y + dist * np.sin(angle)
            ipsi  = rng.uniform(0, 2 * np.pi)

        u = rng.uniform(0.6, 1.2)
        return cls(x=ix, y=iy, psi=ipsi, u=u)
