"""Rebuild the tables and the two four-state figure data files with Python and NumPy.

Run from any directory. Distances and RK4 steps are specified in main().
"""

from dataclasses import dataclass
from math import asin, ceil, exp, log, pi, sqrt
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CUTOFFS = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11)


@dataclass
class Model:
    cuts: tuple
    centres: np.ndarray   # In both benchmarks b_i(x) = centres[i] - x.
    rates: object


def benchmarks():
    two = np.array([[-.5, .5], [.5, -.5]])
    r = 1 / (3 - sqrt(2))
    base = r * np.array([[0, 1, .5, .5], [1, 0, 1, 2],
                         [1, 1, 0, 1], [1, 1, 1, 0]])

    def four_rates(x):
        q = base.copy()
        q[0, 2] *= exp(.8 * x)
        np.fill_diagonal(q, -q.sum(axis=1))
        return q

    return (Model((0., 1.), np.array([0., 1.]), lambda x: two),
            Model((-1., 0., 1.), np.array([0., 0., 1., -1.]), four_rates))


class Branch:
    """Unit anchor flux columns and their modewise integrals towards one cut."""

    def __init__(self, model, cut, anchor, distances, step):
        self.cut = cut
        self.sign = np.sign(anchor - cut)
        self.regular = model.centres != cut
        radius = abs(anchor - cut)
        n = len(model.centres)
        self.flux = {radius: np.eye(n)}
        self.mass = {radius: np.zeros((n, n))}

        def rhs(t, state):
            offset = (anchor - cut) * exp(-t)
            # This expression retains the small speed even when cut is nonzero.
            speeds = (model.centres - cut) - offset
            weighted = (abs(offset) / speeds)[:, None] * state[:n]
            return np.vstack((-self.sign * (model.rates(cut + offset).T @ weighted),
                              weighted))

        state = np.vstack((self.flux[radius], self.mass[radius]))
        start = 0.
        for h in sorted(set(distances) - {radius}, reverse=True):
            assert 0 < h < radius
            end = log(radius / h)
            count = max(1, ceil((end - start) / step))
            dt = (end - start) / count
            for k in range(count):
                t = start + k * dt
                k1 = rhs(t, state)
                k2 = rhs(t + dt / 2, state + dt * k1 / 2)
                k3 = rhs(t + dt / 2, state + dt * k2 / 2)
                k4 = rhs(t + dt, state + dt * k3)
                state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            self.flux[h], self.mass[h] = state[:n].copy(), state[n:].copy()
            start = end


def branches(model, step, distances):
    return [(Branch(model, left, (left + right) / 2, distances, step),
             Branch(model, right, (left + right) / 2, distances, step))
            for left, right in zip(model.cuts, model.cuts[1:])]


def match(intervals, h):
    n = len(intervals[0][0].regular)
    total_columns = n * len(intervals)
    constraints = []
    mass = np.zeros(total_columns)
    for k, (left, right) in enumerate(intervals):
        block = slice(k * n, (k + 1) * n)
        mass[block] = (left.mass[h] + right.mass[h]).sum(axis=0)
        for side, branch in enumerate((left, right)):
            if k > 0 and side == 0:
                continue  # The preceding interval already added this interface.
            rows = np.zeros((sum(branch.regular), total_columns))
            rows[:, block] = branch.flux[h][branch.regular]
            if side == 1 and k + 1 < len(intervals):
                next_left = intervals[k + 1][0]
                next_block = slice((k + 1) * n, (k + 2) * n)
                rows[:, next_block] = -next_left.flux[h][branch.regular]
            constraints.append(rows)
    matrix = np.vstack([*constraints, mass])
    d = np.zeros(len(matrix))
    d[-1] = 1
    v, _, rank, sv = np.linalg.lstsq(matrix, d, rcond=None)
    assert rank == total_columns
    return v.reshape(-1, n), np.linalg.norm(matrix @ v - d), sv[0] / sv[-1]


def arcsine_check(segments, h, v):
    # Analytic continuation of the computed anchor on the retained interval.
    current = v.sum()
    amplitude = v[1] - v[0]
    tail = 4 * asin(sqrt(h)) / pi
    symmetric_error = tail + abs(pi * amplitude - 1) * (1 - tail)
    assert abs(current) < 1e-12  # The two fluxes are opposite by reflection.
    # For nonzero roundoff current, this L1 estimate differs by at most 2|current|.
    left = segments[0][0]
    prob = ((left.mass[h] - left.mass[.1]) @ v).sum()
    return symmetric_error, abs(prob - 2 * asin(sqrt(.1)) / pi)


def four_check(segments, h, anchors):
    left, right = segments[0][1], segments[1][0]
    trace = (left.flux[h] @ anchors[0])[2]  # left flux estimate of p_3(0)
    masses = [((side.mass[h] - side.mass[.01]) @ v)[:2].sum()
              for side, v in zip((left, right), anchors)]
    return np.array([trace, *masses])


def save_curves(model, segments, h, anchors, grid):
    mass_before = 0.
    mode_masses = np.zeros(len(model.centres))
    for k, (left, right) in enumerate(segments):
        v = anchors[k]
        left_mass = (left.mass[h] @ v).sum()
        points = []
        for branch in (left, right):
            for distance in grid:
                offset = branch.sign * distance
                x = branch.cut + offset
                p = (branch.flux[distance] @ v) / ((model.centres - branch.cut) - offset)
                part = (branch.mass[distance] @ v).sum()
                cdf = mass_before + left_mass - branch.sign * part
                points.append((x, *p, cdf))
        rows = np.unique(np.array(points), axis=0)
        np.savetxt(ROOT.parent / "figures" / f"profile_{k+1}.dat", rows, fmt="%.12g",
                   header="x p1 p2 p3 p4 cdf", comments="")
        local_masses = (left.mass[h] + right.mass[h]) @ v
        mode_masses += local_masses
        mass_before += local_masses.sum()
        if k == 0:
            print("F(0)", mass_before)
    mean = model.centres @ mode_masses
    print("Mode masses", mode_masses, "stationary mean from drift balance", mean)
    # The total incoming rate to mode 2 is r per exterior state, and exit is 4r.
    np.testing.assert_allclose(mode_masses[1], .2, atol=3e-9, rtol=0)
    np.testing.assert_allclose(mean, -.0504237507, atol=3e-9, rtol=0)


def run(step, grid, save=False):
    two, four = benchmarks()
    distances = set(grid) | set(CUTOFFS) | {.01, .1}
    pairs = [branches(model, step, distances) for model in (two, four)]
    beta_rows, four_rows = [], []
    for h in CUTOFFS:
        v, resid, cond = match(pairs[0], h)
        err, event = arcsine_check(pairs[0], h, v[0])
        beta_rows.append([h, err, event, resid, cond])
        v, resid, cond = match(pairs[1], h)
        four_rows.append([h, *four_check(pairs[1], h, v), resid, cond])
    if save:
        save_curves(four, pairs[1], CUTOFFS[-1], v, grid)
    return np.array(beta_rows), np.array(four_rows)


def main():
    grid = np.unique(np.r_[np.geomspace(.0001, .05, 35), np.linspace(.05, .5, 80)])
    coarse = run(.02, grid)
    fine = run(.01, grid, save=True)
    for name, values, earlier, labels in zip(
            ("arcsine", "four_state"), fine, coarse,
            ("cutoff L1 event_error residual condition",
             "cutoff crossing left_mass right_mass residual condition")):
        np.savetxt(ROOT / (name + ".dat"), values, header=labels, comments="", fmt="%.12g")
        print(name, labels, values, sep="\n")
        differences = abs(values - earlier).max(axis=0)
        print("max step-halving changes by column", differences)
        assert np.max(differences[1:-1]) < 5e-8
    beta, four = fine
    # Cutting epsilon by 100 reduces the two-state L1 error by about ten.
    assert np.all((beta[:-1, 1] / beta[1:, 1] > 9) & (beta[:-1, 1] / beta[1:, 1] < 11))
    np.testing.assert_allclose(four[-1, 1:4], [.1699425761, .0208581955, .0176002994],
                               rtol=0, atol=3e-9)


if __name__ == "__main__":
    main()
