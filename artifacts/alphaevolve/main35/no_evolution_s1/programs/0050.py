"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def time_left():
        return time_budget - (time.perf_counter() - start_time)

    def is_valid(centers, radii):
        tol = 1e-9
        if np.any(radii <= 0) or np.isnan(radii).any() or np.isnan(centers).any():
            return False
        if np.any(centers[:, 0] - radii < -tol) or np.any(centers[:, 0] + radii > 1 + tol):
            return False
        if np.any(centers[:, 1] - radii < -tol) or np.any(centers[:, 1] + radii > 1 + tol):
            return False
        # Check overlaps
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist < r_sum - tol):
            return False
        return True

    def repair_packing(centers, radii):
        # Scale radii down slightly to ensure absolute validity
        tol = 1e-9
        # Boundary constraints
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1 - centers[:, 1])
        
        # Pairwise distance constraints
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        # dist >= r_i + r_j
        # We can iteratively adjust
        for _ in range(5):
            r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
            violation = r_sum - dist
            np.fill_diagonal(violation, 0)
            max_viol = np.max(violation, axis=1)
            if np.all(max_viol <= tol):
                break
            # Reduce radii of violating pairs
            for i in range(n):
                for j in range(n):
                    if i != j:
                        d = dist[i, j]
                        rs = radii[i] + radii[j]
                        if d < rs:
                            # reduce both proportionally
                            factor = d / rs
                            radii[i] *= factor * 0.999
                            radii[j] *= factor * 0.999
        return centers, np.maximum(radii, 1e-5)

    def generate_initial_layouts():
        layouts = []
        
        # Layout 1: Grid with varying sizes (larger near center or corners)
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        centers = np.array([[(i + 1) * 1.0 / (k + 1), (j + 1) * 1.0 / (k + 1)] 
                            for i in range(k) for j in range(k)][:n])
        # Add jitter
        np.random.seed(42)
        centers += np.random.uniform(-0.02, 0.02, centers.shape)
        centers = np.clip(centers, 0.1, 0.9)
        radii = np.full(n, r * 0.9)
        layouts.append((centers, radii))

        # Layout 2: Hexagonal-ish layout
        centers_list = []
        rows = int(np.ceil(np.sqrt(n)))
        y_step = 1.0 / (rows + 1)
        idx = 0
        for r_idx in range(rows):
            y = (r_idx + 1) * y_step
            cols = rows if r_idx % 2 == 0 else rows - 1
            x_step = 1.0 / (cols + 1)
            for c_idx in range(cols):
                if idx >= n:
                    break
                x = (c_idx + 1) * x_step
                centers_list.append([x, y])
                idx += 1
            if idx >= n:
                break
        while len(centers_list) < n:
            centers_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(centers_list[:n])
        radii = np.full(n, 0.05)
        layouts.append((centers, radii))

        # Layout 3: Random centers with larger radii optimization target
        for seed in range(5):
            np.random.seed(seed)
            centers = np.random.uniform(0.1, 0.9, (n, 2))
            radii = np.random.uniform(0.02, 0.08, n)
            layouts.append((centers, radii))
            
        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Fallback initial packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    fallback_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r)
    best_centers, best_radii = repair_packing(fallback_centers, fallback_radii)
    best_score = np.sum(best_radii)

    layouts = generate_initial_layouts()

    for centers_init, radii_init in layouts:
        if time_left() < 0.2:
            break
            
        x0 = np.hstack([centers_init.flatten(), radii_init])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            rads = x[2*n:]
            return -np.sum(rads)

        # Constraints
        def constraint_bounds(x):
            # r_i <= x_i <= 1 - r_i
            # r_i <= y_i <= 1 - r_i
            # r_i >= 0.01
            centers = x[:2*n].reshape((n, 2))
            rads = x[2*n:]
            res = []
            for i in range(n):
                xi, yi = centers[i]
                ri = rads[i]
                res.append(xi - ri)
                res.append(1 - ri - xi)
                res.append(yi - ri)
                res.append(1 - ri - yi)
                res.append(ri - 0.005)
            return np.array(res)

        def constraint_overlap(x):
            centers = x[:2*n].reshape((n, 2))
            rads = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    res.append(dist - (rads[i] + rads[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            time_per_opt = min(2.0, max(0.2, time_left() / 3))
            res = minimize(objective, x0, method='SLSQP', constraints=cons,
                           options={'maxiter': 100, 'ftol': 1e-4, 'iprint': 0},
                           tol=1e-4)
            if res.success or res.fun < 0:
                opt_centers = res.x[:2*n].reshape((n, 2))
                opt_radii = res.x[2*n:]
                opt_centers, opt_radii = repair_packing(opt_centers, opt_radii)
                if is_valid(opt_centers, opt_radii):
                    score = np.sum(opt_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = opt_centers
                        best_radii = opt_radii
        except Exception:
            continue

    # Final polish/repair just in case
    best_centers, best_radii = repair_packing(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
