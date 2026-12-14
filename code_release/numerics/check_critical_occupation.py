"""Check four-state stationary moments and one-sided masses by exact path integration."""

import numpy as np


def occupation(paths=256, duration=2000.0, burn=100.0, seed=20261121):
    """Uniformize at 4*r. Both holding-time evolution and time integrals are analytic."""
    r = 1 / (3 - np.sqrt(2))
    eta = 0.8
    # In units of r the row sums are 1.5+exp(eta*x)/2, 4, 3, 3.
    rng = np.random.default_rng(seed)
    centres = np.array([0.0, 0.0, 1.0, -1.0])
    x = np.zeros(paths)
    state = np.full(paths, 2, dtype=int)
    time = np.zeros(paths)
    stats = np.zeros((paths, 6))
    stop = duration + burn
    while np.any(time < stop):
        dt = np.minimum(rng.exponential(1 / (4*r), paths), stop - time)
        centre = centres[state]
        skip = np.clip(burn - time, 0, dt)
        delta = dt - skip
        start = centre + (x - centre) * np.exp(-skip)
        offset = start - centre
        loss = -np.expm1(-delta)
        stats[:, 0] += centre*delta + offset*loss
        stats[:, 1] += centre**2*delta + 2*centre*offset*loss - offset**2*np.expm1(-2*delta)/2
        for column, radius in [(2, 0.01), (4, 0.001)]:
            # In states 0 and 1, x(t)=start*exp(-t) and its sign is constant.
            entry = np.log(np.maximum(abs(start), radius) / radius)
            inside = np.maximum(delta - entry, 0) * (state < 2)
            stats[:, column] += inside * (start < 0)
            stats[:, column+1] += inside * (start > 0)
        x = centre + (x - centre) * np.exp(-dt)
        time = np.minimum(time + dt, stop)
        choice = 4*rng.random(paths)
        new = state.copy()
        for i in range(4):
            mask = state == i
            if i == 0:
                rates = [(1, 1), (2, np.exp(eta*x)/2), (3, 0.5)]
            elif i == 1:
                rates = [(0, 1), (2, 1), (3, 2)]
            else:
                rates = [(0, 1), (1, 1), (5-i, 1)]
            floor = 0
            for dest, rate in rates:
                new[mask & (choice >= floor) & (choice < floor + rate)] = dest
                floor = floor + rate
        state = new
    per_path = stats / duration
    return per_path.mean(axis=0), per_path.std(axis=0, ddof=1) / np.sqrt(paths)


if __name__ == "__main__":
    mean, se = occupation()
    for label, value, error in zip(
        ["E[x]", "E[x^2]", "M-(.01)", "M+(.01)", "M-(.001)", "M+(.001)"], mean, se
    ):
        print(f"{label:10s} {value:.10f}  SE {error:.10f}")
