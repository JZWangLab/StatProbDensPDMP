"""Regenerate all three plot tables with Python and NumPy.

The two-coordinate integration follows the companion numerics/check_four_state_threshold.m.
Run this file from any directory. Only the three sibling .dat files are written.
"""

from math import ceil, exp, factorial, log, sqrt
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
RC = 1 / (3 - sqrt(2))
MID = log(2.0)


def four_mode(r, suppressed=False):
    base = r * np.array([[0., 1., .5, .5], [1., 0., 1., 2.],
                         [1., 1., 0., 1.], [1., 1., 1., 0.]])

    def rates(x):
        q = base.copy()
        q[0, 2] *= exp(.8 * x)
        if suppressed:
            q[2:, :2] *= x * x
        np.fill_diagonal(q, -q.sum(axis=1))
        return q

    return rates


def directed_chain(rate):
    # Modes 1, 2, 3, +, - in the paper.
    q = np.zeros((5, 5))
    q[0, 1] = q[1, 2] = rate
    q[2, 3:] = rate / 2
    q[3:, 0] = q[3, 4] = q[4, 3] = 1.
    np.fill_diagonal(q, -q.sum(axis=1))
    return lambda x: q


def integrate(derivative, start, initial, samples, max_step):
    """Classical RK4, landing on every requested logarithmic coordinate."""
    t, y = start, initial.copy()
    result = []
    for end in samples:
        n = max(1, ceil((end - t) / max_step))
        dt = (end - t) / n
        for _ in range(n):
            k1 = derivative(t, y)
            k2 = derivative(t + dt / 2, y + dt * k1 / 2)
            k3 = derivative(t + dt / 2, y + dt * k2 / 2)
            k4 = derivative(t + dt, y + dt * k3)
            y += dt * (k1 + 2*k2 + 2*k3 + k4) / 6
            t += dt
        result.append(y.copy())
        t = end
    return np.array(result)


def half_profile(rates, side, centre_t, edge_h, step):
    """End branch has unit amplitude. The last state variable integrates mass."""
    qe = rates(side)
    size = len(qe)
    end_mode = size - (2 if side > 0 else 1)
    e = -qe[end_mode, end_mode]  # all drifts in both examples have slope -1
    cutoff = 1e-11
    end_flux = -side * qe[end_mode] / e
    initial = np.r_[end_flux, cutoff**e / e]
    centres = np.r_[np.zeros(size-2), 1., -1.]

    def from_endpoint(t, y):
        h = exp(t)
        x = side * (1 - h)
        b = centres - x
        b[end_mode] = side * h
        density_scaled = (h / b) * y[:-1]
        flux_rate = -side * (rates(x).T @ density_scaled) - e * y[:-1]
        return np.r_[flux_rate, h**e * density_scaled.sum()]

    h_ascending = np.r_[edge_h[::-1], .5]
    edge = integrate(from_endpoint, log(cutoff), initial, np.log(h_ascending), step)
    endpoint_density = (side * edge[:-1, end_mode] * h_ascending[:-1]**(e-1))[::-1]
    flux = .5**e * edge[-1, :-1]
    initial = np.r_[flux[:-2] / (-side * .5), flux[-2:], edge[-1, -1]]

    def to_centre(t, y):
        h = exp(-t)
        x = side * h
        # Store turning densities and the two signed crossing fluxes.
        density = y[:-1].copy()
        density[-2:] /= centres[-2:] - x
        transfer = rates(x).T @ density
        return np.r_[y[:-3] + transfer[:-2], -x * transfer[-2:], h * density.sum()]

    mid = integrate(to_centre, MID, initial, centre_t, step)
    assert (mid[:, :-3] > 0).all() and (endpoint_density > 0).all()
    trace = mid[-1, -3]
    np.testing.assert_allclose(mid[-1, -2], -trace, rtol=5e-7)
    return mid[:, :-3] / trace, endpoint_density / trace, mid[-1, -1] / trace


def profile(rates, centre_t, edge_h, step):
    halves = [half_profile(rates, side, centre_t, edge_h, step) for side in (-1, 1)]
    mass = sum(half[2] for half in halves)
    return ([half[0] / mass for half in halves], halves[1][1] / mass, 1 / mass)


def compute(step):
    powers = np.linspace(1, 6, 81)
    h = 10.**(-powers)
    t_critical = np.linspace(2, 28, 79)
    all_t = np.unique(np.r_[-np.log(h), t_critical, 48., 60.])
    shape_rows = [powers]
    critical_rows = [t_critical]
    r_values = [.25, 1/3, .5, RC, 1.]
    for r in r_values:
        halves, end_density, trace = profile(four_mode(r), all_t, h, step)
        index = np.searchsorted(all_t, -np.log(h))
        turning = halves[1][index].sum(axis=1)
        shape_rows += [turning / turning[0], end_density / end_density[0]]
        slope = np.log10(end_density[-1] / end_density[-2]) / (powers[-1]-powers[-2])
        np.testing.assert_allclose(slope, 1-3*r, atol=3e-5)
        if r == RC:
            np.testing.assert_allclose(trace, .1699425761, rtol=1e-7)
            v = np.array([1., sqrt(2)-1])
            log_slope = v * (v.sum() * 2*r*trace / (v @ v))
            for sol in halves:
                np.testing.assert_allclose((sol[-1]-sol[-2])/12, log_slope, rtol=1e-6)
                critical_rows.extend(sol[np.searchsorted(all_t, t_critical)].T)

    halves, _, _ = profile(four_mode(RC, suppressed=True), all_t, h, step)
    for sol in halves:
        np.testing.assert_allclose(sol[-1], sol[-2], rtol=1e-7)
        np.testing.assert_allclose(sol[-1, 1]/sol[-1, 0], sqrt(2)-1, rtol=1e-7)
        critical_rows.extend(sol[np.searchsorted(all_t, t_critical)].T)

    t = np.geomspace(2., 120., 85)
    chain_rows = [t]
    for rate in (.7, 1., 1.5):
        halves, _, trace = profile(directed_chain(rate), t, h, step)
        np.testing.assert_allclose(*halves, rtol=1e-7)
        curves = halves[1] / (2*trace)  # g_* = 2*trace
        if rate < 1:
            curves *= np.exp(-(1-rate)*t)[:, None]
            np.testing.assert_allclose(curves[-1, 1:]/curves[-1, :-1],
                                       rate*t[-1]/np.array([1, 2]), rtol=.06)
        elif rate == 1:
            expected = [t[-1]**j/factorial(j) for j in (1, 2, 3)]
            np.testing.assert_allclose(curves[-1], expected, rtol=.06)
        else:
            expected = (rate/(rate-1))**np.arange(3) / (rate-1)
            np.testing.assert_allclose(curves[-1], expected, rtol=1e-8)
        chain_rows.extend(curves.T)
    return dict(thresholds=np.column_stack(shape_rows), inflow=np.column_stack(critical_rows),
                chain=np.column_stack(chain_rows))


if __name__ == '__main__':
    coarse, fine = compute(.04), compute(.02)
    headers = {
        'thresholds': 's inA endA inB endB inC endC inD endD inE endE',
        'inflow': 't posL1 posL2 posR1 posR2 zeroL1 zeroL2 zeroR1 zeroR2',
        'chain': 't low1 low2 low3 crit1 crit2 crit3 high1 high2 high3',
    }
    for name, values in fine.items():
        np.testing.assert_allclose(coarse[name], values, rtol=3e-6)
        np.savetxt(OUT / (name + '.dat'), values, header=headers[name],
                   comments='', fmt='%.10g')
        print(name, values.shape, 'max relative step difference',
              np.max(np.abs(coarse[name]/values - 1)))
