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
    
    # Initial hexagonal-like grid layout
    k = int(np.ceil(np.sqrt(n)))
    x_lin = np.linspace(0.12, 0.88, k)
    y_lin = np.linspace(0.12, 0.88, k)
    xx, yy = np.meshgrid(x_lin, y_lin)
    base_centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    
    best_centers = base_centers.copy()
    best_radii = np.full(n, 0.035)
    best_score = -1.0

    def pack_score(x):
        return -np.sum(x[2*n:])

    bounds = [(0.001, 0.999)] * (2 * n) + [(1e-5, 0.5)] * n

    tri_i, tri_j = np.triu_indices(n, k=1)

    def constraint_containment(x):
        X = x[:n]
        Y = x[n:2*n]
        R = x[2*n:]
        return np.concatenate([X - R, 1.0 - X - R, Y - R, 1.0 - Y - R])

    def constraint_overlap(x):
        X = x[:n]
        Y = x[n:2*n]
        R = x[2*n:]
        dx = X[tri_i] - X[tri_j]
        dy = Y[tri_i] - Y[tri_j]
        dist = np.sqrt(dx**2 + dy**2 + 1e-16)
        return dist - (R[tri_i] + R[tri_j])

    cons = [
        {'type': 'ineq', 'fun': constraint_containment},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]

    num_tries = 16
    for attempt in range(num_tries):
        if time.perf_counter() - start_time > 0.75 * time_budget:
            break

        rng = np.random.default_rng(1337 + attempt * 37)
        if attempt == 0:
            init_X = best_centers[:, 0]
            init_Y = best_centers[:, 1]
            init_R = np.full(n, 0.04)
        elif attempt == 1:
            indices = np.arange(n)
            theta = 0.4 * np.sqrt(indices + 1) * 2 * np.pi
            radius_spiral = 0.42 * np.sqrt((indices + 1) / n)
            init_X = np.clip(0.5 + radius_spiral * np.cos(theta), 0.05, 0.95)
            init_Y = np.clip(0.5 + radius_spiral * np.sin(theta), 0.05, 0.95)
            init_R = np.full(n, 0.035)
        elif attempt == 2:
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            init_X = np.clip(0.5 + 0.35 * np.cos(angles), 0.05, 0.95)
            init_Y = np.clip(0.5 + 0.35 * np.sin(angles), 0.05, 0.95)
            init_R = np.full(n, 0.04)
        else:
            jitter = rng.uniform(-0.12, 0.12, size=(n, 2))
            init_X = np.clip(base_centers[:, 0] + jitter[:, 0], 0.05, 0.95)
            init_Y = np.clip(base_centers[:, 1] + jitter[:, 1], 0.05, 0.95)
            init_R = np.full(n, rng.uniform(0.02, 0.05))

        x0 = np.concatenate([init_X, init_Y, init_R])

        try:
            res = minimize(pack_score, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 600, 'ftol': 1e-9, 'disp': False})
            if res.success or res.fun < -best_score:
                current_score = -res.fun
                if current_score > best_score:
                    sol = res.x
                    c_cand = np.column_stack((sol[:n], sol[n:2*n]))
                    r_cand = sol[2*n:]
                    
                    # Strict validation
                    valid = True
                    for i in range(n):
                        ri = r_cand[i]
                        xi, yi = c_cand[i]
                        if ri <= 0 or xi < ri - 1e-9 or xi > 1 - ri + 1e-9 or yi < ri - 1e-9 or yi > 1 - ri + 1e-9:
                            valid = False
                            break
                        for j in range(i + 1, n):
                            if np.hypot(xi - c_cand[j, 0], yi - c_cand[j, 1]) < ri + r_cand[j] - 1e-7:
                                valid = False
                                break
                        if not valid:
                            break
                    if valid:
                        best_score = current_score
                        best_centers = c_cand
                        best_radii = r_cand
        except Exception:
            pass

    # Iterative greedy growth phase
    if time.perf_counter() - start_time < 0.94 * time_budget:
        for _ in range(40):
            improved = False
            for i in range(n):
                xi, yi = best_centers[i]
                max_r = min(xi, 1 - xi, yi, 1 - yi)
                for j in range(n):
                    if i == j:
                        continue
                    d = np.hypot(xi - best_centers[j, 0], yi - best_centers[j, 1])
                    max_r = min(max_r, d - best_radii[j])
                if max_r > best_radii[i] + 1e-10:
                    best_radii[i] = max_r - 1e-11
                    improved = True
            if not improved:
                break

    # Final robust safety checks and projection ensuring 1e-9 tolerance compliance
    for _ in range(20):
        valid = True
        for i in range(n):
            best_radii[i] = max(1e-6, best_radii[i])
            best_centers[i, 0] = np.clip(best_centers[i, 0], best_radii[i], 1.0 - best_radii[i])
            best_centers[i, 1] = np.clip(best_centers[i, 1], best_radii[i], 1.0 - best_radii[i])

            if best_centers[i, 0] - best_radii[i] < 0:
                best_radii[i] = best_centers[i, 0] - 1e-9
            if 1.0 - best_centers[i, 0] - best_radii[i] < 0:
                best_radii[i] = 1.0 - best_centers[i, 0] - 1e-9
            if best_centers[i, 1] - best_radii[i] < 0:
                best_radii[i] = best_centers[i, 1] - 1e-9
            if 1.0 - best_centers[i, 1] - best_radii[i] < 0:
                best_radii[i] = 1.0 - best_centers[i, 1] - 1e-9

        for i in range(n):
            for j in range(i + 1, n):
                d = np.hypot(best_centers[i, 0] - best_centers[j, 0], best_centers[i, 1] - best_centers[j, 1])
                min_d = best_radii[i] + best_radii[j]
                if d < min_d - 1e-12:
                    overlap = (min_d - d) / 2.0 + 1e-11
                    best_radii[i] = max(1e-6, best_radii[i] - overlap)
                    best_radii[j] = max(1e-6, best_radii[j] - overlap)
                    valid = False
        if valid:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
