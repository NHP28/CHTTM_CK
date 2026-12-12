"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    # Define helper to check validity and clean up radii
    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(5):
            # Enforce boundary
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1.0 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1.0 - centers[:, 1])
            radii = np.maximum(radii, 1e-5)
            # Enforce pairwise non-overlap
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-16)
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, None] + radii[None, :]
            violation = r_sum - dist
            np.fill_diagonal(violation, 0)
            max_viol = np.max(violation)
            if max_viol <= 1e-9:
                break
            # Scale back radii proportionally or shift
            radii *= 0.99
        return centers, radii

    def evaluate(c, r):
        return np.sum(r)

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Generate diverse initial seeds
    seeds = []
    
    # Seed 1: Grid-like
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.4 / k
    c_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    r_grid = np.full(n, r_init)
    seeds.append((c_grid, r_grid))

    # Seed 2: Hexagonal-ish or jittered
    np.random.seed(42)
    for _ in range(5):
        c_rand = np.random.uniform(0.2, 0.8, size=(n, 2))
        r_rand = np.full(n, 0.05)
        seeds.append((c_rand, r_rand))

    # Seed 3: Corner / edge loaded + center
    c_corners = np.array([
        [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9],
        [0.5, 0.1], [0.5, 0.9], [0.1, 0.5], [0.9, 0.5],
        [0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7],
        [0.5, 0.5], [0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8],
        [0.5, 0.3], [0.5, 0.7], [0.3, 0.5], [0.7, 0.5],
        [0.15, 0.3], [0.85, 0.3], [0.15, 0.7], [0.85, 0.7], [0.5, 0.2]
    ][:n])
    r_corners = np.full(n, 0.08)
    seeds.append((c_corners, r_corners))

    # Optimization loop across seeds
    for c_init, r_init in seeds:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        # Decision vector x: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.001, 0.999)) # x
        for i in range(n):
            bounds.append((0.001, 0.999)) # y
        for i in range(n):
            bounds.append((1e-4, 0.499))  # r

        # Constraints
        # 1. Containment: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0, etc.
        def constraint_containment(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            c1 = cx - r
            c2 = (1.0 - r) - cx
            c3 = cy - r
            c4 = (1.0 - r) - cy
            return np.concatenate([c1, c2, c3, c4])

        # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
        # Equivalent to: dist^2 - (r_i + r_j)^2 >= 0
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        def constraint_overlap(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            res = np.zeros(len(pairs))
            for idx, (i, j) in enumerate(pairs):
                dx = cx[i] - cx[j]
                dy = cy[i] - cy[j]
                dist_sq = dx*dx + dy*dy
                rad_sum = r[i] + r[j]
                res[idx] = dist_sq - rad_sum*rad_sum
            return res

        constraints = [
            {'type': 'ineq', 'fun': constraint_containment},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])

        try:
            res = minimize(
                objective, x0, method='SLSQP', bounds=bounds, constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-5}
            )
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = evaluate(c_opt, r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    if best_centers is None:
        best_centers, best_radii = make_valid(c_grid, r_grid)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
