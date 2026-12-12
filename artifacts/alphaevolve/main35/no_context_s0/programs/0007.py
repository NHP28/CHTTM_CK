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
    
    # Initial grid-based layout for fallback and starting point
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    best_centers = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
    best_radii = np.full(n, r_base * 0.95)
    best_score = np.sum(best_radii)

    def pack_score(x):
        return -np.sum(x[2*n:])

    # We pack variables as [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    bounds = [(0, 1)] * (2 * n) + [(1e-5, 0.5)] * n

    # Helper to build constraints for minimize
    # 1) Containment: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
    # 2) Non-overlap: dist(i, j) >= r_i + r_j
    
    def constraint_containment(x):
        X = x[:n]
        Y = x[n:2*n]
        R = x[2*n:]
        c = []
        for i in range(n):
            c.append(X[i] - R[i])
            c.append(1 - R[i] - X[i])
            c.append(Y[i] - R[i])
            c.append(1 - R[i] - Y[i])
        return np.array(c)

    def constraint_overlap(x):
        X = x[:n]
        Y = x[n:2*n]
        R = x[2*n:]
        c = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.sqrt((X[i] - X[j])**2 + (Y[i] - Y[j])**2)
                c.append(dist - (R[i] + R[j]))
        return np.array(c)

    cons = [
        {'type': 'ineq', 'fun': constraint_containment},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]

    # Try a few randomized perturbations of the grid/hex layout to find better local optima
    num_tries = 3
    for attempt in range(num_tries):
        if time.perf_counter() - start_time > 0.8 * time_budget:
            break

        # Generate jittered initial guess
        rng = np.random.default_rng(42 + attempt)
        if attempt == 0:
            init_X = best_centers[:, 0]
            init_Y = best_centers[:, 1]
            init_R = best_radii * 0.9
        else:
            init_X = np.clip(best_centers[:, 0] + rng.uniform(-0.03, 0.03, n), 0.1, 0.9)
            init_Y = np.clip(best_centers[:, 1] + rng.uniform(-0.03, 0.03, n), 0.1, 0.9)
            init_R = np.full(n, 0.05)

        x0 = np.concatenate([init_X, init_Y, init_R])

        try:
            res = minimize(pack_score, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 150, 'ftol': 1e-5, 'disp': False})
            if res.success or res.fun < -best_score:
                current_score = -res.fun
                if current_score > best_score:
                    sol = res.x
                    c_cand = np.column_stack((sol[:n], sol[n:2*n]))
                    r_cand = sol[2*n:]
                    # Validate strictly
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

    # Safety shrinkage to guarantee tolerance compliance
    best_radii = np.maximum(1e-6, best_radii - 1e-7)
    for i in range(n):
        xi, yi = best_centers[i]
        ri = best_radii[i]
        best_centers[i, 0] = np.clip(xi, ri, 1 - ri)
        best_centers[i, 1] = np.clip(yi, ri, 1 - ri)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
