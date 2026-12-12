"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        tol = 1e-9
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # containment
        if np.any(centers[:, 0] - radii < -tol) or np.any(centers[:, 0] + radii > 1 + tol):
            return False
        if np.any(centers[:, 1] - radii < -tol) or np.any(centers[:, 1] + radii > 1 + tol):
            return False
        # non-overlap
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist + tol < r_sum):
            return False
        return True

    def make_valid(centers, radii):
        tol = 1e-8
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        # iteratively push apart overlapping circles and fix boundaries
        for _ in range(50):
            changed = False
            for i in range(n):
                # boundaries
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if d < req:
                        if d < 1e-8:
                            # perturb
                            centers[j] += np.array([1e-5, 1e-5])
                            d = np.linalg.norm(centers[i] - centers[j])
                        overlap = req - d
                        # shrink radii proportionally or push centers
                        factor = d / req if req > 0 else 1.0
                        radii[i] *= 0.99 * factor
                        radii[j] *= 0.99 * factor
                        changed = True
            if not changed:
                break
        radii = np.maximum(radii, 1e-4)
        return centers, radii

    best_sum = -1.0
    best_c = None
    best_r = None

    # Generate candidate initial layouts
    candidates = []
    
    # 1. Grid with varying radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    centers_grid = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_base * 0.9)
    # Make some circles larger/smaller
    for i in range(n):
        if i % 3 == 0:
            radii_grid[i] *= 1.2
        elif i % 3 == 1:
            radii_grid[i] *= 0.8
    candidates.append((centers_grid, radii_grid))

    # 2. Hexagonal-ish layout
    centers_hex = []
    radii_hex = []
    row = 0
    y = 0.1
    idx = 0
    while idx < n:
        x_offset = 0.05 if row % 2 == 1 else 0.1
        x = x_offset
        while x < 0.9 and idx < n:
            centers_hex.append([x, y])
            radii_hex.append(0.08 if (idx % 4 == 0) else 0.06)
            x += 0.18
            idx += 1
        y += 0.15
        row += 1
    if len(centers_hex) == n:
        candidates.append((np.array(centers_hex), np.array(radii_hex)))

    # 3. Random perturbations and other grids
    np.random.seed(42)
    for _ in range(5):
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.random.uniform(0.04, 0.12, n)
        candidates.append((c, r))

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        centers_init, radii_init = make_valid(centers_init, radii_init)
        
        x0 = np.concatenate([centers_init.flatten(), radii_init])

        # Objective: maximize sum of radii -> minimize negative sum
        def obj(x):
            return -np.sum(x[2*n:])

        # Constraints
        cons = []
        
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        def create_containment_cons(i):
            return [
                {'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx] - x[2*n + idx]},       # x_i - r_i >= 0
                {'type': 'ineq', 'fun': lambda x, idx=i: 1 - x[2*idx] - x[2*n + idx]},   # 1 - x_i - r_i >= 0
                {'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx+1] - x[2*n + idx]},     # y_i - r_i >= 0
                {'type': 'ineq', 'fun': lambda x, idx=i: 1 - x[2*idx+1] - x[2*n + idx]}, # 1 - y_i - r_i >= 0
                {'type': 'ineq', 'fun': lambda x, idx=i: x[2*n + idx] - 1e-5}            # r_i >= 1e-5
            ]
        
        for i in range(n):
            for c in create_containment_cons(i):
                cons.append(c)

        # Non-overlap constraints: dist(i, j) >= r_i + r_j -> dist^2 >= (r_i + r_j)^2
        def create_overlap_cons(i, j):
            return {
                'type': 'ineq',
                'fun': lambda x: (x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2 - (x[2*n + i] + x[2*n + j])**2
            }

        for i in range(n):
            for j in range(i + 1, n):
                cons.append(create_overlap_cons(i, j))

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(obj, x0, method='SLSQP', bounds=bounds, constraints=cons, 
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cur_c = res.x[:2*n].reshape((n, 2))
                cur_r = res.x[2*n:]
                cur_c, cur_r = make_valid(cur_c, cur_r)
                if is_valid(cur_c, cur_r):
                    cur_sum = np.sum(cur_r)
                    if cur_sum > best_sum:
                        best_sum = cur_sum
                        best_c = cur_c.copy()
                        best_r = cur_r.copy()
        except Exception:
            continue

    if best_c is not None and is_valid(best_c, best_r):
        return best_c, best_r

    # Fallback to valid grid packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.49 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.95)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
