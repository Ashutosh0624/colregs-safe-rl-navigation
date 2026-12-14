"""
@brief   Stratified close-encounter generator (finding F4).
@author  Ashutosh Kumar Tiwari
@date    14 Dec 2026

Uniform random intruder placement gives a close encounter in about 15% of
episodes. This generator builds episodes in which, if neither ship
manoeuvres, the nominal closest point of approach is 0-2 L. Classes cycle
with the seed: 0 = head-on, 1 = give-way crossing (intruder from
starboard), 2 = overtaken (faster intruder from astern).

Nominal own-ship motion: straight line toward the waypoint at speed 1.0
(the initial surge speed). The policy does not move exactly like this, so
the CPA is nominal, not the realised one; the realised minimum separation
is logged per episode.

Results on this set hold for this encounter distribution only; they are
not rates for the uniform distribution.
"""
import numpy as np

CLASSES = ("HEAD_ON", "CROSSING", "OVERTAKEN")
OWN_U = 1.0


def _cpa(px, py, vx, vy):
    v2 = vx * vx + vy * vy
    t = -(px * vx + py * vy) / v2
    return float(np.hypot(px + vx * t, py + vy * t)), float(t)


def make_episode(seed):
    """Return dict(cls, goal, intruder=(x, y, psi, u), dcpa, tcpa)."""
    cls = CLASSES[seed % 3]
    rng = np.random.default_rng(seed)
    for _ in range(10_000):
        theta = rng.uniform(-np.pi, np.pi)              # course to waypoint
        wp = rng.uniform(25.0, 28.0)
        if cls == "HEAD_ON":
            ipsi = theta + np.pi + rng.uniform(-np.radians(8), np.radians(8))
            iu = rng.uniform(0.6, 1.2)
        elif cls == "CROSSING":
            ipsi = theta - np.pi / 2 + rng.uniform(-np.radians(30), np.radians(30))
            iu = rng.uniform(0.6, 1.2)
        else:
            ipsi = theta + rng.uniform(-np.radians(10), np.radians(10))
            iu = rng.uniform(1.3, 1.5)                   # faster, comes up from astern
        t_meet = rng.uniform(4.0, 30.0)
        mx, my = OWN_U * t_meet * np.cos(theta), OWN_U * t_meet * np.sin(theta)
        off = rng.uniform(-2.0, 2.0)
        nx, ny = -np.sin(ipsi), np.cos(ipsi)             # normal to intruder course
        ix = mx + off * nx - iu * np.cos(ipsi) * t_meet
        iy = my + off * ny - iu * np.sin(ipsi) * t_meet
        d0 = float(np.hypot(ix, iy))
        rvx = iu * np.cos(ipsi) - OWN_U * np.cos(theta)
        rvy = iu * np.sin(ipsi) - OWN_U * np.sin(theta)
        dcpa, tcpa = _cpa(ix, iy, rvx, rvy)
        meet_dist = OWN_U * tcpa
        if not (8.0 <= d0 <= 15.0 and dcpa <= 2.0 and 0 < tcpa and meet_dist <= wp - 3.0):
            continue
        # check the class from own ship's view at the start
        beta = np.degrees(np.arctan2(np.sin(np.arctan2(iy, ix) - theta),
                                     np.cos(np.arctan2(iy, ix) - theta)))
        ok = {"HEAD_ON": abs(beta) < 15,
              "CROSSING": 15 < beta < 112.5,
              "OVERTAKEN": abs(beta) > 112.5}[cls]
        if ok:
            return dict(cls=cls, goal=(wp * np.cos(theta), wp * np.sin(theta)),
                        own_psi=theta, intruder=(ix, iy, ipsi, iu),
                        dcpa=dcpa, tcpa=tcpa, d0=d0)
    raise RuntimeError(f"no {cls} episode for seed {seed}")
