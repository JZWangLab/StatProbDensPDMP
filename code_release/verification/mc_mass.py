"""Monte Carlo check of Table 3 (Section 6, four-mode system at r = r_c).

Reproduces the scheme the manuscript describes: a homogeneous proposal clock of rate
4r, switching probabilities evaluated at the position at each proposal, and occupation
times inside each deterministic segment integrated exactly.  256 independent paths,
burn-in 100, observation time 2000, standard errors across paths.

The four target intervals are the ones of Table 3; only the turning modes 1 and 2
(index 0, 1) contribute.
"""

from __future__ import annotations

import sys

import numpy as np

import fluxmatch as fm

RATE = fm.RC
CLOCK = 4.0 * RATE          # homogeneous proposal rate
C = np.array([0.0, 0.0, 1.0, -1.0])   # drift b_i(x) = C_i - x
TARGETS = [(-0.01, 0.0), (0.0, 0.01), (-0.001, 0.0), (0.0, 0.001)]
TURNING = (0, 1)


def occupancy(x0, mode, tau, a, b, c):
    """Time spent inside (a,b) during a segment of length tau starting at x0 in `mode`."""
    cc = c[mode]
    u = x0 - cc
    if abs(u) < 1e-300:
        return tau if a < cc < b else 0.0
    A, B = a - cc, b - cc
    lo, hi = (A / u, B / u)
    if lo > hi:
        lo, hi = hi, lo
    if hi <= 0.0:
        return 0.0
    lo = max(lo, 0.0)
    if lo <= 0.0 and hi <= 0.0:
        return 0.0
    # e^{-t} in (lo, hi)  ->  t in (-log hi, -log lo)
    t_lo = -np.log(hi) if hi > 0 else np.inf
    t_hi = -np.log(lo) if lo > 0 else np.inf
    t_lo = max(t_lo, 0.0)
    t_hi = min(t_hi, tau)
    return max(0.0, t_hi - t_lo)


def one_path(rng, burn_in, horizon):
    """Return the vector of joint occupation times, averaged over modes 1 and 2 only."""
    model = fm.four_mode(RATE, eta=0.8)
    acc = np.zeros(len(TARGETS))
    x, mode = 0.0, 0
    t = 0.0
    end_obs = burn_in + horizon
    while t < end_obs:
        dt = rng.exponential(1.0 / CLOCK)
        t_next = t + dt
        obs_lo = max(t, burn_in)
        if t_next > obs_lo:
            span = min(t_next, end_obs) - obs_lo
            if mode in TURNING:
                for k, (a, b) in enumerate(TARGETS):
                    acc[k] += occupancy(x, mode, span, a, b, C)
        # propagate the flow
        x = C[mode] + (x - C[mode]) * np.exp(-dt)
        t = t_next
        if t >= end_obs:
            break
        # attempt a switch at this position
        Q = model.Q(x)
        total = -Q[mode, mode]
        if total > 0 and rng.random() < total / CLOCK:
            probs = Q[mode].copy()
            probs[mode] = 0.0
            probs = probs / probs.sum()
            mode = int(rng.choice(len(probs), p=probs))
    return acc / horizon


def main(np_paths=256, burn_in=100.0, horizon=2000.0, seed=20261205):
    rng = np.random.default_rng(seed)
    res = np.array([one_path(rng, burn_in, horizon) for _ in range(np_paths)])
    mean = res.mean(axis=0)
    se = res.std(axis=0, ddof=1) / np.sqrt(np_paths)

    paper_mean = np.array([0.02105001, 0.01732228, 0.00310761, 0.00246397])
    paper_se = np.array([0.00030899, 0.00026673, 0.00011720, 0.00009504])
    stat_eq = np.array([0.02085820, 0.01760030, 0.00293269, 0.00259877])

    print("=== Table 3 (seed %d, %d paths, burn-in %.0f, horizon %.0f) ===" % (seed, np_paths, burn_in, horizon))
    print("interval          stat.eq.     paper MC     paper SE     mine MC      mine SE     |diff|/SE(paper)")
    names = ["(-0.01,0)", "(0,0.01)", "(-0.001,0)", "(0,0.001)"]
    for k, nm in enumerate(names):
        z = abs(mean[k] - paper_mean[k]) / paper_se[k]
        print("  %-14s %-12.8f %-12.8f %-12.8f %-12.8f %-12.8f %.2f"
              % (nm, stat_eq[k], paper_mean[k], paper_se[k], mean[k], se[k], z))
    print("\n  mine vs stationary equation, in units of my SE:")
    for k, nm in enumerate(names):
        print("  %-14s %+.2f SE" % (nm, (mean[k] - stat_eq[k]) / se[k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
