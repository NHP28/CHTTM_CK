"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Bounds check
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlap check
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist < min_dist - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
        for _ in range(50):
            changed = False
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-16)
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
            violation = min_dist - dist
            max_viol = np.max(violation)
            if max_viol <= 1e-9:
                break
            # Push overlapping circles apart
            for i in range(n):
                for j in range(i + 1, n):
                    d = dist[i, j]
                    req = radii[i] + radii[j]
                    if d < req:
                        over = req - d
                        if d > 1e-8:
                            dir_vec = (centers[j] - centers[i]) / d
                        else:
                            dir_vec = np.array([1.0, 0.0])
                        shift = dir_vec * (over * 0.5 + 1e-8)
                        centers[i] -= shift
                        centers[j] += shift
                        changed = True
            centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
            if not changed:
                break
        
        # Final shrink if needed
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        pair_max = dist / (np.ones((n, n)) + np.eye(n)) # safe division
        # reduce radii uniformly or individually if tight
        for _ in range(20):
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
            violation = min_dist - dist
            np.fill_diagonal(violation, 0)
            max_v = np.max(violation)
            if max_v <= 1e-12:
                break
            radii -= max_v * 0.51
            radii = np.maximum(radii, 1e-5)
        
        centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
        return centers, radii

    # Generate diverse initial candidates
    candidates = []
    
    # Candidate 1: Grid with varying radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    c_list = []
    r_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) < n:
                c_list.append([(2 * i + 1) * r_base, (2 * j + 1) * r_base])
                # Vary radii slightly to allow packing denser
                r_list.append(r_base * (0.9 + 0.2 * ((i + j) % 2)))
    candidates.append((np.array(c_list), np.array(r_list)))

    # Candidate 2: Hexagonal-ish layout
    c_list = []
    r_list = []
    rows = int(np.ceil(np.sqrt(n * 1.1)))
    idx = 0
    for row in range(rows):
        cols = rows
        for col in range(cols):
            if len(c_list) < n:
                y = (row + 0.5) / rows
                x = (col + 0.5 + (row % 2) * 0.5) / cols
                c_list.append([x, y])
                r_list.append(0.4 / rows)
    if len(c_list) == n:
        candidates.append((np.array(c_list), np.array(r_list)))

    # Candidate 3: Random valid starting points
    np.random.seed(42)
    for _ in range(5):
        r_rand = np.random.uniform(0.03, 0.08, n)
        c_rand = np.random.uniform(r_rand[:, None], 1.0 - r_rand[:, None], (n, 2))
        candidates.append((c_rand, r_rand))

    best_centers, best_radii = None, None
    best_score = -1.0

    for init_c, init_r in candidates:
        init_c, init_r = make_valid(init_c, init_r)
        if not is_valid(init_c, init_r):
            continue
            
        x0 = np.concatenate([init_c.flatten(), init_r])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def obj(x):
            return -np.sum(x[2*n:])

        # Constraints
        cons = []
        
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        def bound_constraint(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - c[i, 0] - r[i])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - c[i, 1] - r[i])
                res.append(r[i] - 1e-4) # min radius
            return np.array(res)

        cons.append({'type': 'ineq', 'fun': bound_constraint})

        # Non-overlap constraints
        def overlap_constraint(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = np.sum((c[i] - c[j])**2)
                    min_dist = r[i] + r[j]
                    res.append(dist_sq - min_dist**2)
            return np.array(res)

        cons.append({'type': 'ineq', 'fun': overlap_constraint})

        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            time_left = time_budget - (time.perf_counter() - start_time)
            if time_left < 0.2:
                break
                
            res = minimize(obj, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 100, 'ftol': 1e-4})
            
            if res.success or res.fun < 0:
                opt_c = res.x[:2*n].reshape((n, 2))
                opt_r = res.x[2*n:]
                opt_c, opt_r = make_valid(opt_c, opt_r)
                if is_valid(opt_c, opt_r):
                    score = np.sum(opt_r)
                    if score > best_score:
                        best_score = score
                        best_centers = opt_c
                        best_radii = opt_r
        except Exception:
            pass

        if time.perf_counter() - start_time > time_budget - 0.2:
            break

    # Fallback if optimization didn't produce anything valid
    if best_centers is None or not is_valid(best_centers, best_radii):
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * r + 0.05, (2 * j + 1) * r + 0.05] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
