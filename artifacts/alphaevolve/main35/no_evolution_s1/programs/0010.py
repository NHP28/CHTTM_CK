"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Helper to check if a packing is strictly valid
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if np.any(radii <= 0) or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        r_sum = radii[:, None] + radii[None, :]
        np.fill_diagonal(r_sum, 0)
        if np.any(dist + 1e-9 < r_sum):
            return False
        return True

    def make_safe(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(20):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-12)
            r_sum = radii[:, None] + radii[None, :]
            np.fill_diagonal(r_sum, 0.0)
            viol = r_sum - dist
            max_viol = np.max(viol)
            if max_viol <= 1e-11:
                break
            # push apart overlapping pairs slightly
            for i in range(n):
                for j in range(i + 1, n):
                    if dist[i, j] < r_sum[i, j]:
                        d = dist[i, j]
                        overlap = r_sum[i, j] - d
                        if d > 1e-8:
                            dir_vec = (centers[j] - centers[i]) / d
                            shift = dir_vec * (overlap * 0.5 + 1e-8)
                            centers[i] -= shift
                            centers[j] += shift
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # final shrinkage to ensure strict validity
        for _ in range(10):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = np.min(dist, axis=1)
            radii = np.minimum(radii, min_dist * 0.499999999)
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1.0 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1.0 - centers[:, 1])
        return centers, radii

    # Generate diverse initial configurations
    candidates = []

    # 1. Grid based with varied radii (larger at corners/edges)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    c_list = []
    r_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) >= n:
                break
            x = (2 * i + 1) * r_base
            y = (2 * j + 1) * r_base
            # Make corners larger
            r = r_base * 0.9
            if (i == 0 or i == k-1) and (j == 0 or j == k-1):
                r = r_base * 1.3
            c_list.append([x, y])
            r_list.append(r)
    if len(c_list) == n:
        candidates.append((np.array(c_list), np.array(r_list)))

    # 2. Random layout with size distribution
    np.random.seed(42)
    for seed_idx in range(5):
        np.random.seed(seed_idx * 13 + 7)
        centers_rnd = np.random.uniform(0.1, 0.9, size=(n, 2))
        radii_rnd = np.random.uniform(0.03, 0.12, size=n)
        centers_rnd, radii_rnd = make_safe(centers_rnd, radii_rnd)
        candidates.append((centers_rnd, radii_rnd))

    best_packing = None
    best_score = -1.0

    # Optimization setup using SLSQP
    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        x0 = np.hstack([c_init.flatten(), r_init])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            centers = x[:2*n].reshape((n, 2))
            radii = x[2*n:]
            res = []
            for i in range(n):
                res.append(centers[i, 0] - radii[i])
                res.append(1.0 - centers[i, 0] - radii[i])
                res.append(centers[i, 1] - radii[i])
                res.append(1.0 - centers[i, 1] - radii[i])
                res.append(radii[i] - 1e-4)
            return np.array(res)

        def constraint_distances(x):
            centers = x[:2*n].reshape((n, 2))
            radii = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    res.append(d - (radii[i] + radii[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_distances}
        ]

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons, 
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.nit > 0:
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape((n, 2))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_safe(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt, r_opt)
        except Exception:
            pass

    # Fallback if optimization didn't produce a valid packing
    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_safe(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
