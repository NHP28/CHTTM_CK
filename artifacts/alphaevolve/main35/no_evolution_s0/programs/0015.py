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
        # containment
        if np.any(centers[:, 0] - radii < 0) or np.any(centers[:, 0] + radii > 1):
            return False
        if np.any(centers[:, 1] - radii < 0) or np.any(centers[:, 1] + radii > 1):
            return False
        # overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - 1e-8):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        # Shrink radii if needed to satisfy overlaps
        for _ in range(5):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, None] + radii[None, :]
            violations = r_sum - dist
            np.fill_diagonal(violations, 0)
            max_viol = np.max(violations, axis=1)
            if np.all(max_viol <= 1e-9):
                break
            # Reduce radii of overlapping circles
            radii -= 0.5 * np.maximum(0, max_viol)
            radii = np.maximum(radii, 1e-5)
            centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        return centers, radii

    # Generate initial guesses
    def get_candidates():
        cands = []
        
        # 1. Grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        # Make some larger, some smaller
        for i in range(n):
            radii[i] = r * (0.8 + 0.4 * (i % 3 == 0))
        cands.append(make_valid(centers, radii))

        # 2. Hexagonal-like staggered rows
        centers_list = []
        radii_list = []
        y = 0.1
        row = 0
        while len(centers_list) < n:
            x_offset = 0.05 if row % 2 == 1 else 0.1
            x = x_offset
            while x < 0.9 and len(centers_list) < n:
                centers_list.append([x, y])
                radii_list.append(0.06)
                x += 0.15
            y += 0.13
            row += 1
        cands.append(make_valid(np.array(centers_list[:n]), np.array(radii_list[:n])))

        # 3. Random valid-ish layout with larger bounds
        np.random.seed(42)
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii = np.random.uniform(0.04, 0.09, size=(n,))
        cands.append(make_valid(centers, radii))

        return cands

    best_centers, best_radii = None, None
    best_score = -1.0

    candidates = get_candidates()
    
    # Also add a fallback simple grid
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    fb_c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    fb_r = np.full(n, r * 0.99)
    best_centers, best_radii = fb_c, fb_r
    best_score = np.sum(fb_r)

    for centers, radii in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        
        x0 = np.concatenate([centers.flatten(), radii])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def obj(x):
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        
        # Containment: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        def con_containment(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - c[i, 0] - r[i])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - c[i, 1] - r[i])
            return np.array(res)

        cons.append({'type': 'ineq', 'fun': con_containment})

        # Non-overlap: dist(i, j) >= r_i + r_j
        def con_overlap(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.sqrt(np.sum((c[i] - c[j])**2))
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        cons.append({'type': 'ineq', 'fun': con_overlap})

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            res = minimize(obj, x0, method='SLSQP', jac=obj_jac, constraints=cons, bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-5})
            if res.success or res.nit > 0:
                opt_c = res.x[:2*n].reshape(n, 2)
                opt_r = res.x[2*n:]
                opt_c, opt_r = make_valid(opt_c, opt_r)
                score = np.sum(opt_r)
                if score > best_score and is_valid(opt_c, opt_r):
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_r
        except Exception:
            continue

    # Final polish / exact constraint enforcement
    best_centers, best_radii = make_valid(best_centers, best_radii)
    if not is_valid(best_centers, best_radii):
        # Fallback to safe grid
        return fb_c, fb_r

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
