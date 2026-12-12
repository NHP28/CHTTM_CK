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
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Pairwise distances
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def clean_and_repair(centers, radii):
        # Shrink/adjust radii to strictly satisfy all constraints
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        # Iteratively push apart overlapping circles
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        changed = True
                        if d < 1e-8:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        overlap = min_d - d
                        centers[i] -= dir_vec * (overlap / 2)
                        centers[j] += dir_vec * (overlap / 2)
            centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
            if not changed:
                break
        
        # Shrink radii if still overlapping
        for _ in range(20):
            overlap_found = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d - 1e-12:
                        overlap_found = True
                        factor = d / min_d
                        radii[i] *= factor * 0.999
                        radii[j] *= factor * 0.999
            if not overlap_found:
                break
                
        # Also ensure boundaries
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1 - centers[:, 1])
        radii = np.maximum(radii, 0.001)
        return centers, radii

    def generate_candidates():
        candidates = []
        
        # 1. Grid with varying radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        # Make some corners larger
        for i in range(n):
            if centers[i, 0] < 0.3 and centers[i, 1] < 0.3:
                radii[i] *= 1.3
        candidates.append((centers, radii))

        # 2. Hexagonal-ish layout
        centers = []
        radii_list = []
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
                x = (c_idx + 1) * x_step + (0.5 * x_step if r_idx % 2 != 0 else 0)
                centers.append([x, y])
                radii_list.append(min(x, 1-x, y, 1-y) * 0.4 + 0.05)
                idx += 1
        if len(centers) == n:
            candidates.append((np.array(centers), np.array(radii_list)))

        # 3. Random perturbed with larger bounds
        np.random.seed(42)
        centers = np.random.uniform(0.15, 0.85, (n, 2))
        radii = np.random.uniform(0.03, 0.08, n)
        candidates.append((centers, radii))

        return candidates

    best_packing = None
    best_score = -1.0

    candidates = generate_candidates()
    
    # Add more randomized candidates
    for seed in range(5):
        np.random.seed(seed * 100)
        centers = np.random.uniform(0.1, 0.9, (n, 2))
        radii = np.random.uniform(0.02, 0.09, n)
        candidates.append((centers, radii))

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        centers_init, radii_init = clean_and_repair(centers_init, radii_init)
        
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1 - c[i, 0] - r[i])
                res.append(c[i, 1] - r[i])
                res.append(1 - c[i, 1] - r[i])
                res.append(r[i] - 0.001)
            return np.array(res)

        def constraint_overlap(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        constraints = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints, 
                           options={'maxiter': 120, 'ftol': 1e-4})
            if res.success or res.fun < 0:
                opt_x = res.x
                opt_c = opt_x[:2*n].reshape(n, 2)
                opt_r = opt_x[2*n:]
                opt_c, opt_r = clean_and_repair(opt_c, opt_r)
                if is_valid(opt_c, opt_r):
                    score = np.sum(opt_r)
                    if score > best_score:
                        best_score = score
                        best_packing = (opt_c.copy(), opt_r.copy())
        except Exception:
            pass

    if best_packing is not None and is_valid(best_packing[0], best_packing[1]):
        return best_packing

    # Fallback to the initial grid packing if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.99)
    centers, radii = clean_and_repair(centers, radii)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
