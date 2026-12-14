"""Flux-matching solver for one-dimensional drift-confined PDMPs.

Implements the scheme described in the manuscript §5.2-§5.4:

  * on the interval between two cuts, integrate the flux ODE
        Phi' = Q(x)^T B(x)^{-1} Phi,        B = diag(b_i),
    for the fundamental matrix U with U(anchor) = I, together with the mass row
        omega = int 1^T B(x)^{-1} U(x) dx,
    in the logarithmic coordinate t = log(|anchor-cut| / |x-cut|), for both
    halves of the interval;
  * assemble M xi = 0 (boundary rows kill the non-vanishing fluxes, interior
    rows equate the crossing fluxes) plus the mass row omega xi = 1;
  * solve by least squares, with every cut optionally pulled back by eps
    (the truncated system S_eps of Theorem 5.4);
  * read densities off as p(x) = B(x)^{-1} U(x) xi.

Convention used throughout:  (U xi)_i  is the flux Phi_i, i.e. the boundary row
for mode i is row i of U.  The mass accumulation is d omega/dt = |x-cut| 1^T B^{-1} U,
which is the manuscript's own statement (Section 5.4, "Numerical integration").

Requires only numpy.
"""

from __future__ import annotations

import argparse
import json
from math import asin, exp, log, pi, sqrt

import numpy as np

# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


class Model:
    """A drift-confined PDMP: drifts x -> b(x), generator x -> Q(x)."""

    def __init__(self, drifts, rates, n, cuts, anchors):
        self.drifts = drifts
        self.rates = rates
        self.n = n
        self.cuts = list(cuts)
        self.anchors = list(anchors)

    def b(self, x):
        return np.asarray(self.drifts(x), dtype=float)

    def Q(self, x):
        return np.asarray(self.rates(x), dtype=float)


def two_mode():
    """[0,1], b_1=-x, b_2=1-x, q_12=q_21=1/2.  Section 5.4 calibration."""

    def drifts(x):
        return np.array([-x, 1.0 - x])

    def rates(x):
        return np.array([[-0.5, 0.5], [0.5, -0.5]])

    return Model(drifts, rates, 2, cuts=[0.0, 1.0], anchors=[0.5])


def four_mode(r, suppressed=False, eta=0.8):
    """[-1,1], b=(1,1,2,0)-x, offdiagonals r*[[0,1,e^{eta x}/2,1/2],...].  Section 6."""
    base = r * np.array(
        [[0.0, 1.0, 0.5, 0.5], [1.0, 0.0, 1.0, 2.0], [1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0]]
    )

    def drifts(x):
        return np.array([-x, -x, 1.0 - x, -1.0 - x])

    def rates(x):
        q = base.copy()
        q[0, 2] *= exp(eta * x)
        if suppressed:
            q[2:, :2] *= x * x
        np.fill_diagonal(q, -q.sum(axis=1))
        return q

    return Model(drifts, rates, 4, cuts=[-1.0, 0.0, 1.0], anchors=[-0.5, 0.5])


RC = 1.0 / (3.0 - sqrt(2.0))

# ---------------------------------------------------------------------------
# RK4 in the logarithmic coordinate
# ---------------------------------------------------------------------------


def _rhs(model, anchor, cut, t, y):
    n = model.n
    U = y[: n * n].reshape(n, n)
    d0 = abs(anchor - cut)
    sigma = 1.0 if anchor > cut else -1.0
    rho = d0 * exp(-t)                      # rho = |x - cut| > 0
    x = cut + sigma * rho
    dxdt = -sigma * rho
    Binv = np.linalg.inv(np.diag(model.b(x)))
    dU = dxdt * (model.Q(x).T @ Binv @ U)
    # mass accumulator:  dM/dt = |x-cut| B^{-1} U,  so  M xi  is the vector of
    # modewise masses int p_i dx and  (1^T M) xi  is the total mass.
    dM = rho * (Binv @ U)
    return np.concatenate([dU.ravel(), dM.ravel()])


def integrate_half(model, anchor, cut, t_targets, step):
    """From the anchor (t=0) toward the cut; land on every t in t_targets.

    Returns (list of U, list of M) with M = int B(x)^{-1} U(x) dx along the segment.
    """
    n = model.n
    y = np.concatenate([np.eye(n).ravel(), np.zeros(n * n)])
    t = 0.0
    outU, outw = [], []
    for t_end in t_targets:
        span = float(t_end) - t
        if span < 0:
            raise ValueError("t_targets must be nondecreasing")
        m = max(1, int(np.ceil(span / step - 1e-12)))
        dt = span / m
        for _ in range(m):
            k1 = _rhs(model, anchor, cut, t, y)
            k2 = _rhs(model, anchor, cut, t + dt / 2, y + dt * k1 / 2)
            k3 = _rhs(model, anchor, cut, t + dt / 2, y + dt * k2 / 2)
            k4 = _rhs(model, anchor, cut, t + dt, y + dt * k3)
            y = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            t += dt
        outU.append(y[: n * n].reshape(n, n).copy())
        outw.append(y[n * n:].reshape(n, n).copy())
        t = t_end
    return outU, outw


# ---------------------------------------------------------------------------
# assembly and solve
# ---------------------------------------------------------------------------


def _live(model, x):
    b = model.b(x)
    scale = max(1.0, np.max(np.abs(b)))
    return [i for i in range(model.n) if abs(b[i]) > 1e-12 * scale]


def assemble(model, eps, step):
    """Build the truncated system S_eps and d (last row is the mass constraint)."""
    n, cuts, anchors = model.n, model.cuts, model.anchors
    m = len(cuts) - 1

    left, right, omega, massM = [], [], [], []
    for k in range(m):
        sL, sR, c = cuts[k], cuts[k + 1], anchors[k]
        tL = log(abs(c - sL) / eps)
        tR = log(abs(sR - c) / eps)
        UL, wL = integrate_half(model, c, sL, [tL], step)
        UR, wR = integrate_half(model, c, sR, [tR], step)
        left.append(UL[0])
        right.append(UR[0])
        massM.append(wL[0] + wR[0])
        omega.append(np.ones(n) @ (wL[0] + wR[0]))

    rows = []

    # NOTE on ordering: xi is blocked by interval, xi = (xi_1, ..., xi_m) with each
    # block of length n.  A coefficient array `vec` of shape (n, m) therefore has the
    # blocks as its *columns*, so it must be flattened column-first (order="F").

    # left boundary: live fluxes vanish -> row i of U, block 0
    for i in _live(model, cuts[0]):
        vec = np.zeros((n, m))
        vec[:, 0] = left[0][i, :]
        rows.append(vec.ravel(order="F"))

    # interior cuts: crossing fluxes agree
    for j in range(1, m):
        for i in _live(model, cuts[j]):
            vec = np.zeros((n, m))
            vec[:, j - 1] = right[j - 1][i, :]
            vec[:, j] = -left[j][i, :]
            rows.append(vec.ravel(order="F"))

    # right boundary
    for i in _live(model, cuts[m]):
        vec = np.zeros((n, m))
        vec[:, m - 1] = right[m - 1][i, :]
        rows.append(vec.ravel(order="F"))

    S = np.array(rows, dtype=float)
    d = np.zeros(S.shape[0])
    S = np.vstack([S, np.concatenate(omega)])
    d = np.r_[d, 1.0]
    return S, d, dict(left=left, right=right, omega=np.concatenate(omega), M=massM)


def solve(model, eps, step=0.01):
    S, d, book = assemble(model, eps, step)
    xi, *_ = np.linalg.lstsq(S, d, rcond=None)
    return dict(
        xi=xi,
        S=S,
        d=d,
        residual=float(np.linalg.norm(S @ xi - d)),
        cond=float(np.linalg.cond(S)),
        book=book,
    )


def density_at(model, anchor, cut, xi, xs, step=0.01):
    """p(x) at positions xs between the anchor and the cut (same side)."""
    d0 = abs(anchor - cut)
    ts = [log(d0 / abs(x - cut)) for x in xs]
    Us, _ = integrate_half(model, anchor, cut, ts, step)
    out = []
    for x, U in zip(xs, Us):
        phi = U @ xi
        out.append(phi / model.b(x))
    return np.array(out)


def flux_at(model, anchor, cut, xi, xs, step=0.01):
    d0 = abs(anchor - cut)
    ts = [log(d0 / abs(x - cut)) for x in xs]
    Us, _ = integrate_half(model, anchor, cut, ts, step)
    return np.array([U @ xi for U in Us])
