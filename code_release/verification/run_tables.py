"""Recompute Table 1 and Table 2 of the manuscript and compare with the printed values.

Table 1 is the two-mode calibration of Section 5.4; Table 2 is the four-mode system
of Section 6 at the interior threshold r = r_c.  Nothing here verifies algebra:
the script re-runs the numerical scheme and compares numbers with numbers.
"""

from __future__ import annotations

import json
import sys
from math import asin, log, pi, sqrt

import numpy as np

import fluxmatch as fm

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def simpson(f, a, b, n):
    if n % 2:
        n += 1
    xs = np.linspace(a, b, n + 1)
    ys = np.array([f(x) for x in xs], dtype=float)
    h = (b - a) / n
    return h / 3.0 * (ys[0] + ys[-1] + 4 * ys[1:-1:2].sum() + 2 * ys[2:-2:2].sum())


def side_mass(model, anchor, cut, xi_block, hmax, n_u=2001, h_min=1e-10):
    """M = int_0^{hmax} (p_1 + p_2)(x) dx, approaching the cut from the side of the anchor.

    `xi_block` is the anchor-flux vector of that interval (length n).  Truncation at
    h_min = 1e-10 leaves a tail of order 1e-9 (integrand ~ log(1/h) e^{-u}), and keeps
    x away from the cut, where float64 would round x onto the cut and make diag(b)
    singular.
    """
    h_min = min(h_min, hmax * 0.5)   # only guard h_min < hmax; never tighten the window
    u_max = log(hmax / h_min)
    us = np.linspace(0.0, u_max, n_u + 1)
    hs = hmax * np.exp(-us)
    sigma = 1.0 if anchor > cut else -1.0
    xs = cut + sigma * hs
    ts = [log(abs(anchor - cut) / h) for h in hs]
    Us, _ = fm.integrate_half(model, anchor, cut, ts, STEP)
    vals = []
    for x, U in zip(xs, Us):
        phi = U @ xi_block
        p = phi / model.b(x)
        vals.append(p[0] + p[1])
    integrand = np.array(vals) * hmax * np.exp(-us)
    h = us[1] - us[0]
    return h / 3.0 * (
        integrand[0] + integrand[-1] + 4 * integrand[1:-1:2].sum() + 2 * integrand[2:-2:2].sum()
    )


# ---------------------------------------------------------------------------
# Table 1
# ---------------------------------------------------------------------------

PAPER_T1 = {
    # eps: (joint L1, absolute event error, residual, kappa2)
    1e-3: (8.0320e-2, 1.2427e-2, 1.4824e-2, 2.134),
    1e-5: (8.0506e-3, 1.1937e-3, 1.4293e-3, 2.213),
    1e-7: (8.0525e-4, 1.1890e-4, 1.4241e-4, 2.221),
    1e-9: (8.0527e-5, 1.1885e-5, 1.4236e-5, 2.221),
    1e-11: (8.0526e-6, 1.1885e-6, 1.4235e-6, 2.221),
}


def table1(step, label):
    model = fm.two_mode()
    p_exact = (2.0 / pi) * asin(sqrt(0.1))
    rows = {}
    print("\n=== Table 1 (%s, RK4 step %.2f) ===" % (label, step))
    print("paper   eps      L1(paper)   L1(mine)    rel     event(paper) event(mine)   rel")
    for eps in (1e-3, 1e-5, 1e-7, 1e-9, 1e-11):
        s = fm.solve(model, eps, step=step)
        u1, u2 = s["xi"]
        J, A = u1 + u2, u2 - u1
        # densities on the retained interval via the analytic continuation
        D = (4.0 / pi) * asin(sqrt(eps))  # exact mass of the two deleted strips
        L1 = D + abs(pi * A - 1.0) * (1.0 - D)
        p_eps = A * 2.0 * (asin(sqrt(0.1)) - asin(sqrt(eps)))
        ev = abs(p_eps - p_exact)
        pl1, pev, pres, pcond = PAPER_T1[eps]
        rows[eps] = dict(
            L1=L1,
            event=ev,
            residual=s["residual"],
            cond=s["cond"],
            A=A,
            J=J,
            rel_L1=abs(L1 / pl1 - 1),
            rel_ev=abs(ev / pev - 1),
        )
        print(
            "        %-8g %.4e  %.4e  %+.1e   %.4e   %.4e  %+.1e"
            % (eps, pl1, L1, L1 / pl1 - 1, pev, ev, ev / pev - 1)
        )
    print("paper   eps      residual(paper) residual(mine)   rel      kappa(paper) kappa(mine)")
    for eps in (1e-3, 1e-5, 1e-7, 1e-9, 1e-11):
        pl1, pev, pres, pcond = PAPER_T1[eps]
        r = rows[eps]
        print(
            "        %-8g %.4e     %.4e      %+.1e   %-6.3f      %.4f"
            % (eps, pres, r["residual"], r["residual"] / pres - 1, pcond, r["cond"])
        )
    return rows


# ---------------------------------------------------------------------------
# Table 2
# ---------------------------------------------------------------------------

PAPER_T2 = {
    1e-3: (0.16951108, 0.01793075, 0.01504363, 1.70e-3),
    1e-7: (0.16994245, 0.02085756, 0.01759971, 4.08e-7),
    1e-11: (0.16994258, 0.02085820, 0.01760030, 6.46e-11),
}


def table2(step):
    model = fm.four_mode(fm.RC, eta=0.8)
    n = model.n
    print("\n=== Table 2 (four-mode at r=r_c, eta=0.8, RK4 step %.2f) ===" % step)
    print("cutoff    p3(0) paper   p3(0) mine    rel      M-(paper)  M-(mine)   rel")
    out = {}
    for eps in (1e-3, 1e-7, 1e-11):
        s = fm.solve(model, eps, step=step)
        xi = s["xi"]
        xiL, xiR = xi[0:n], xi[n : 2 * n]  # interval (-1,0), interval (0,1)
        # p_3 at the left cutoff, mode 3 is non-vanishing there
        xL = -eps
        pL = fm.density_at(model, -0.5, 0.0, xiL, [xL], step=step)[0]
        p3 = pL[2]
        Mm = side_mass(model, -0.5, 0.0, xiL, 0.01, h_min=max(eps, 1e-10))
        Mp = side_mass(model, 0.5, 0.0, xiR, 0.01, h_min=max(eps, 1e-10))
        pp3, pMm, pMp, pres = PAPER_T2[eps]
        out[eps] = dict(p3=p3, Mminus=Mm, Mplus=Mp, residual=s["residual"], xi=xi)
        print(
            "        %-8g %-12.8f  %-12.8f %+.1e   %-10.8f %-10.8f %+.1e"
            % (eps, pp3, p3, p3 / pp3 - 1, pMm, Mm, Mm / pMm - 1)
        )
    print("\ncutoff    M+(paper)  M+(mine)   rel      residual(paper) residual(mine)")
    for eps in (1e-3, 1e-7, 1e-11):
        pp3, pMm, pMp, pres = PAPER_T2[eps]
        r = out[eps]
        print(
            "        %-8g %-10.8f %-10.8f %+.1e   %.2e          %.2e"
            % (eps, pMp, r["Mplus"], r["Mplus"] / pMp - 1, pres, r["residual"])
        )
    return out


# ---------------------------------------------------------------------------

STEP = 0.01  # set from the command line in main()


def main(argv):
    global STEP
    step = float(argv[1]) if len(argv) > 1 else 0.01
    STEP = step
    t1 = table1(step, "main grid")
    t2 = table2(step)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
