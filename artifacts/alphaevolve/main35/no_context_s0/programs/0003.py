"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()

    # Initial hexagonal-like grid placement
    k = int(np.ceil(np.sqrt(n)))
    x = np.linspace(0.1, 0.9, k)
    y = np.linspace(0.1, 0.9, k)
    xx, yy = np.meshgrid(x, y)
    coords = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    
    # Small initial radius
    init_r = 0.05
    # Decision variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
    x0 = np.hstack([coords.ravel(), np.full(n, init_r)])

    # Bounds: centers in [r, 1-r], radii in [1e-4, 0.5]
    bounds = []
    for _ in range(n):
        bounds.append((0.001, 0.999))
        bounds.append((0.001, 0.999))
    for _ in range(n):
        bounds.append((1e-4, 0.5))

    # Objective: maximize sum of radii -> minimize negative sum
    def objective(var):
        radii = var[2 * n :]
        return -np.sum(radii)

    # Constraints
    constraints = []

    # 1. Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
    def containment(var):
        centers = var[: 2 * n].reshape(n, 2)
        radii = var[2 * n :]
        res = []
        for i in range(n):
            res.append(centers[i, 0] - radii[i])
            res.append(1.0 - centers[i, 0] - radii[i])
            res.append(centers[i, 1] - radii[i])
            res.append(1.0 - centers[i, 1] - radii[i])
        return np.array(res)

    constraints.append({'type': 'ineq', 'fun': containment})

    # 2. Non-overlap constraints: dist(c_i, c_j) - r_i - r_j >= 0
    def non_overlap(var):
        centers = var[: 2 * n].reshape(n, 2)
        radii = var[2 * n :]
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                res.append(dist - (radii[i] + radii[j]))
        return np.array(res)

    constraints.append({'type': 'ineq', 'fun': non_overlap})

    # Run optimization with SLSQP, keeping track of time
    # We can use a callback or adjust maxiter
    elapsed = time.perf_counter() - start_time
    remaining_time = max(0.5, time_budget - elapsed - 0.5)

    options = {'maxiter': 200, 'ftol': 1e-6, 'disp': False}
    
    try:
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options=options,
        )
        if res.success or res.fun < -1e-5:
            best_var = res.x
        else:
            best_var = x0
    except Exception:
        best_var = x0

    centers = best_var[: 2 * n].reshape(n, 2)
    radii = best_var[2 * n :]

    # Final safety check and projection to ensure strict validity
    for i in range(n):
        radii[i] = max(1e-5, radii[i])
        centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
        centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])

    # Shrink slightly if any overlap remains due to numerical tolerances
    for _ in range(3):
        valid = True
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                min_d = radii[i] + radii[j]
                if d < min_d - 1e-12:
                    overlap = (min_d - d) / 2.0
                    radii[i] = max(1e-5, radii[i] - overlap - 1e-6)
                    radii[j] = max(1e-5, radii[j] - overlap - 1e-6)
                    valid = False
            # Check containment
            if centers[i, 0] - radii[i] < 0:
                radii[i] = centers[i, 0] - 1e-9
            if 1.0 - centers[i, 0] - radii[i] < 0:
                radii[i] = 1.0 - centers[i, 0] - 1e-9
            if centers[i, 1] - radii[i] < 0:
                radii[i] = centers[i, 1] - 1e-9
            if 1.0 - centers[i, 1] - radii[i] < 0:
                radii[i] = 1.0 - centers[i, 1] - 1e-9
        if valid:
            break

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
