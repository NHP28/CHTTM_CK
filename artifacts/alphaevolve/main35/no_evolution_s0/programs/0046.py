"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(centers, radii):
        # Enforce bounds
        radii = np.clip(radii, 1e-6, 0.5)
        for _ in range(10):
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        if d > 1e-12:
                            factor = d / (radii[i] + radii[j])
                            radii[i] *= factor * 0.9999
                            radii[j] *= factor * 0.9999
        return centers, radii

    def evaluate(centers, radii):
        centers, radii = make_valid(centers, radii)
        return np.sum(radii), centers, radii

    best_score = -1.0
    best_centers = None
    best_radii = None

    # Generate candidate initial layouts
    candidates = []

    # 1. Grid
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    c_grid = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    r_grid = np.full(n, r * 0.9)
    candidates.append((c_grid, r_grid))

    # 2. Hexagonal-ish perturbation
    c_hex = c_grid.copy()
    for i in range(n):
        if i % 2 == 1:
            c_hex[i, 0] += r * 0.5
    c_hex = np.clip(c_hex, 0.1, 0.9)
    candidates.append((c_hex, np.full(n, r * 0.85)))

    # 3. Random restarts
    np.random.seed(42)
    for _ in range(5):
        c_rand = np.random.uniform(0.2, 0.8, size=(n, 2))
        r_rand = np.full(n, 0.05)
        candidates.append((c_rand, r_rand))

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        def obj(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - c[i, 0] - r[i])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - c[i, 1] - r[i])
                res.append(r[i] - 1e-5)
            return np.array(res)

        def constraint_overlap(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = minimize(obj, x0, method='SLSQP', constraints=cons, options={'maxiter': 100, 'ftol': 1e-4})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                score, c_val, r_val = evaluate(c_opt, r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_val
                    best_radii = r_val
        except Exception:
            pass

    if best_centers is None:
        best_centers, best_radii = make_valid(c_grid, r_grid)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
