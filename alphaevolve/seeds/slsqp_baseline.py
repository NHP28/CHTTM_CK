"""Human-written reference (no LLM): random multi-start + SLSQP on (x, y, r).

It is not part of the evolutionary search. It answers one question for the report:
how far does a standard constrained optimiser get under the same time budget and
the same verifier as the evolved programs?
"""


# EVOLVE-BLOCK-START
import time

import numpy as np
from scipy.optimize import minimize


def repair(centers, radii):
    """Shrink radii until every constraint holds exactly."""
    c = np.clip(centers, 1e-6, 1 - 1e-6)
    r = np.minimum(np.maximum(radii, 1e-9), np.minimum(c, 1 - c).min(axis=1))
    for _ in range(200):
        changed = False
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                d = np.hypot(*(c[i] - c[j]))
                if r[i] + r[j] > d:
                    scale = d / (r[i] + r[j])
                    r[i] *= scale
                    r[j] *= scale
                    changed = True
        if not changed:
            break
    return c, r * (1 - 1e-12)


def construct_packing(n, time_budget):
    start = time.perf_counter()
    rng = np.random.default_rng(0)
    i, j = np.triu_indices(n, 1)

    def objective(z):
        return -z[2 * n:].sum()

    def gradient(z):
        g = np.zeros_like(z)
        g[2 * n:] = -1.0
        return g

    def constraints(z):
        c, r = z[:2 * n].reshape(n, 2), z[2 * n:]
        gaps = np.sqrt(((c[i] - c[j]) ** 2).sum(axis=1) + 1e-18) - r[i] - r[j]
        return np.concatenate([gaps, c[:, 0] - r, c[:, 1] - r, 1 - c[:, 0] - r, 1 - c[:, 1] - r])

    bounds = [(0.0, 1.0)] * (2 * n) + [(1e-4, 0.5)] * n
    best, longest = None, 0.0
    while best is None or time.perf_counter() - start + 1.5 * longest < 0.85 * time_budget:
        tick = time.perf_counter()
        z0 = np.concatenate([rng.uniform(0.08, 0.92, 2 * n), np.full(n, 0.03)])
        result = minimize(objective, z0, jac=gradient, bounds=bounds, method='SLSQP',
                          constraints=[{'type': 'ineq', 'fun': constraints}],
                          options={'maxiter': 150, 'ftol': 1e-9})
        centers, radii = repair(result.x[:2 * n].reshape(n, 2), result.x[2 * n:].copy())
        if best is None or radii.sum() > best[1].sum():
            best = (centers, radii)
        longest = max(longest, time.perf_counter() - tick)
    return best
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
