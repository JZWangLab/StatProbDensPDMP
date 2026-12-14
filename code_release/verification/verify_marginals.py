"""Verify the global quantities of Section 6 the paper tabulates from the matched law.

Checks, against a fresh eps=1e-11 solve:
  * the mode marginal  Pr(I=i) = sum_k  omega_k . xi_k   (mass accumulator, per mode);
  * the exact identity  Pr(I=2) = 1/5  (stated in the paper as an independent check);
  * the total mass 1 and  Pr(X<0);
  * E[X] = Pr(I=3) - Pr(I=4)   (generator tested against f_i(x)=x);
  * the logarithmic coefficients  Pg_0  via difference quotients in t = log(1/h).
"""

from __future__ import annotations

import sys
from math import log

import numpy as np

import fluxmatch as fm

STEP = 0.01
EPS = 1e-11


def main():
    model = fm.four_mode(fm.RC, eta=0.8)
    n = model.n
    sol = fm.solve(model, EPS, step=STEP)
    xi = sol["xi"]
    omega = sol["book"]["omega"]

    # mode marginals: M_k xi_k is the vector of modewise masses on interval k
    mass = np.zeros(n)
    left = np.zeros(n)
    for k in range(2):
        block = sol["book"]["M"][k] @ xi[k * n : (k + 1) * n]
        mass += block
        if k == 0:
            left = block

    paper = np.array([0.33389833, 0.20000000, 0.20783896, 0.25826271])
    print("=== mode marginal Pr(I=i), eps=%.0e ===" % EPS)
    for i in range(n):
        print("  mode %d : mine %.8f   paper %.8f   diff %+.2e"
              % (i + 1, mass[i], paper[i], mass[i] - paper[i]))
    print("  total mass   : %.12f   (must be 1)" % mass.sum())
    print("  Pr(I=2) exact : 1/5 = 0.2 ; mine = %.12f ; diff %+.2e"
          % (mass[1], mass[1] - 0.2))
    print("  E[X] = Pr(I=3)-Pr(I=4) = %.8f   paper -0.05042375   diff %+.2e"
          % (mass[2] - mass[3], (mass[2] - mass[3]) + 0.05042375))

    # Pr(X<0): accumulate the mass on the left interval
    print("  Pr(X<0) = sum over modes on (-1,0) = %.8f   paper 0.57577206   diff %+.2e"
          % (left.sum(), left.sum() - 0.57577206))

    # logarithmic coefficients P g_0 via difference quotients in t = log(1/h)
    print("\n=== logarithmic coefficients P g_0 (difference quotients) ===")
    xs = [-1e-23, -1e-27]
    ts = [log(1.0 / abs(x)) for x in xs]
    vals = []
    for x in xs:
        phi = fm.flux_at(model, -0.5, 0.0, xi[0:n], [x], step=STEP)[0]
        vals.append(phi[0:2] / (-x))  # p_i = Phi_i / b_i, b_i = -x on the left
    slope = (vals[0] - vals[1]) / (ts[0] - ts[1])
    paper_pg = np.array([0.258721895, 0.107166118])
    for i in range(2):
        print("  mode %d : mine %.9f   paper %.9f   rel %+.2e"
              % (i + 1, slope[i], paper_pg[i], slope[i] / paper_pg[i] - 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
