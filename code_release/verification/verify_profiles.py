"""Verify figure 4 data (profile_1/2.dat) against an independent flux-matching solve,
and check the two step-halving statements of the manuscript.

Nothing here certifies algebra; it compares numbers produced by two independent
routes (the committed .dat tables and a fresh solve of the flux ODE).
"""

from __future__ import annotations

import sys
from math import log

import numpy as np

import fluxmatch as fm

STEP = 0.01
EPS = 1e-11
FIGS = r"G:\DeepSeekProj\projects\StatProbDensPDMP\figures"


def load(name):
    path = FIGS + "\\" + name
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.readline().split()
        data = np.loadtxt(fh)
    return head, data


def density_on(model, anchor, cut, xi, xs, step=STEP):
    """p(x) for xs on one side of the anchor, approaching `cut`."""
    d0 = abs(anchor - cut)
    xs = np.asarray(xs, dtype=float)
    ts = np.log(d0 / np.abs(xs - cut))
    idx = np.argsort(ts)
    Us, _ = fm.integrate_half(model, anchor, cut, list(ts[idx]), step)
    out = np.empty((len(xs), model.n))
    for j, U in zip(idx, Us):
        out[j] = U @ xi / model.b(xs[j])
    return out


def verify_profile(model, fname, anchor, cut_left, cut_right, xi_left, xi_right, n):
    head, data = load(fname)
    xs = data[:, 0]
    ref = data[:, 1 : 1 + n]
    mine = np.empty_like(ref)
    left = xs < anchor
    if left.any():
        mine[left] = density_on(model, anchor, cut_left, xi_left, xs[left])
    if (~left).any():
        mine[~left] = density_on(model, anchor, cut_right, xi_right, xs[~left])
    scale = np.maximum(np.abs(ref), 1e-30)
    rel = np.abs(mine - ref) / scale
    print(
        "  %-16s n=%d  x in [%.4f, %.4f]  max|rel| = %.3e  (median %.3e)  worst at x=%.4f"
        % (fname, len(xs), xs.min(), xs.max(), rel.max(), np.median(rel), xs[np.unravel_index(np.argmax(rel), rel.shape)[0]])
    )
    # cumulative probability: integrate the verified density on the given grid
    rho = ref.sum(axis=1)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(xs))])
    cref = data[:, -1]
    dcdf = np.abs(cdf - cref + cref[0])
    print("      cdf column vs trapezoid of the density column: max|diff| = %.3e" % dcdf.max())
    return rel.max()


def main():
    model = fm.four_mode(fm.RC, eta=0.8)
    n = model.n
    sol = fm.solve(model, EPS, step=STEP)
    xiL, xiR = sol["xi"][0:n], sol["xi"][n : 2 * n]
    print("=== Figure 4 data, eps=%.0e, RK4 step %.2f ===" % (EPS, STEP))
    verify_profile(model, "profile_1.dat", -0.5, -1.0, 0.0, xiL, xiL, n)
    verify_profile(model, "profile_2.dat", 0.5, 0.0, 1.0, xiR, xiR, n)

    # ---- step halving ----
    print("\n=== step halving (0.01 -> 0.02) ===")
    two = fm.two_mode()
    worst = 0.0
    for eps in (1e-3, 1e-5, 1e-7, 1e-9, 1e-11):
        vals = []
        for step in (STEP, 2 * STEP):
            s = fm.solve(two, eps, step=step)
            u1, u2 = s["xi"]
            A = u2 - u1
            D = (4.0 / np.pi) * np.arcsin(np.sqrt(eps))
            vals.append(D + abs(np.pi * A - 1.0) * (1.0 - D))
        diff = abs(vals[0] - vals[1])
        worst = max(worst, diff)
        print("  eps=%-8g  L1(0.01)=%.12e  L1(0.02)=%.12e  |diff|=%.3e" % (eps, vals[0], vals[1], diff))
    print("  worst two-mode L1 step difference = %.3e   (paper: at most 3.3e-10)" % worst)

    return 0


if __name__ == "__main__":
    sys.exit(main())
