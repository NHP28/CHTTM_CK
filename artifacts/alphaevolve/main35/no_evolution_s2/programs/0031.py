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
        if np.any(radii <= 0) or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlaps
        dists = np.sqrt(np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=-1))
        np.fill_diagonal(dists, np.inf)
        min_dist = dists.min()
        r_sum = radii[:, None] + radii[None, :]
        np.fill_diagonal(r_sum, 0)
        max_r_sum = r_sum.max()
        return min_dist >= max_r_sum - 1e-9

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        # Iteratively push apart overlapping circles and fix boundaries
        for _ in range(30):
            changed = False
            for i in range(n):
                centers[i, 0] = max(radii[i], min(1 - radii[i], centers[i, 0]))
                centers[i, 1] = max(radii[i], min(1 - radii[i], centers[i, 1]))
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    target = radii[i] + radii[j]
                    if dist < target:
                        if dist < 1e-8:
                            diff = np.array([1.0, 0.0])
                            dist = 1.0
                        shift = (target - dist) / 2.0
                        dir_v = diff / dist
                        centers[i] += dir_v * shift
                        centers[i, 0] = max(radii[i], min(1 - radii[i], centers[i, 0]))
                        centers[i, 1] = max(radii[i], min(1 - radii[i], centers[i, 1]))
                        centers[j] -= dir_v * shift
                        centers[j, 0] = max(radii[j], min(1 - radii[j], centers[j, 0]))
                        centers[j, 1] = max(radii[j], min(1 - radii[j], centers[j, 1]))
                        changed = True
            if not changed:
                break
        
        # Shrink radii slightly if needed to strictly satisfy constraints
        for _ in range(10):
            valid = True
            centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
            if np.any(centers[:, 0] - radii < 0) or np.any(centers[:, 0] + radii > 1) or \
               np.any(centers[:, 1] - radii < 0) or np.any(centers[:, 1] + radii > 1):
                valid = False
            dists = np.sqrt(np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=-1))
            np.fill_diagonal(dists, np.inf)
            r_sum = radii[:, None] + radii[None, :]
            if np.any(dists < r_sum):
                valid = False
            if valid:
                break
            radii *= 0.995
        return centers, radii

    def generate_candidates():
        cands = []
        # 1. Grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k])[:n]
        radii = np.full(n, r * 0.9)
        # Make corners slightly larger
        for i in range(n):
            if (centers[i, 0] < 0.2 or centers[i, 0] > 0.8) and (centers[i, 1] < 0.2 or centers[i, 1] > 0.8):
                radii[i] *= 1.2
        cands.append((centers.copy(), radii.copy()))

        # 2. Concentric rings + center
        centers = [[0.5, 0.5]]
        radii_list = [0.15]
        # Inner ring
        for i in range(6):
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.28 * np.cos(angle), 0.5 + 0.28 * np.sin(angle)])
            radii_list.append(0.12)
        # Outer ring / corners
        for i in range(4):
            angle = i * np.pi / 2 + np.pi / 4
            centers.append([0.5 + 0.42 * np.cos(angle), 0.5 + 0.42 * np.sin(angle)])
            radii_list.append(0.08)
        # Fill remaining
        while len(centers) < n:
            angle = np.random.uniform(0, 2 * np.pi)
            dist = np.random.uniform(0.1, 0.48)
            centers.append([0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)])
            radii_list.append(0.05)
        centers = np.array(centers[:n])
        radii = np.array(radii_list[:n])
        cands.append(make_valid(centers, radii))

        # 3. Random valid-ish layout
        np.random.seed(42)
        centers = np.random.uniform(0.1, 0.9, (n, 2))
        radii = np.full(n, 0.05)
        cands.append(make_valid(centers, radii))

        return cands

    best_centers = None
    best_radii = None
    best_score = -1.0

    candidates = generate_candidates()
    
    # Fallback default
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    fallback_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k])[:n]
    fallback_radii = np.full(n, r * 0.99)
    best_centers = fallback_centers
    best_radii = fallback_radii
    best_score = np.sum(best_radii)

    # SLSQP Optimization for each candidate
    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.hstack([centers_init.flatten(), radii_init])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraints_func(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            
            # Boundary constraints: r <= c_x <= 1-r, r <= c_y <= 1-r
            # i.e., c_x - r >= 0, 1 - r - c_x >= 0
            b_min_x = c[:, 0] - r
            b_max_x = 1 - r - c[:, 0]
            b_min_y = c[:, 1] - r
            b_max_y = 1 - r - c[:, 1]
            
            # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
            # dist^2 - (r_i + r_j)^2 >= 0
            d_list = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = np.sum((c[i] - c[j]) ** 2)
                    req = (r[i] + r[j]) ** 2
                    d_list.append(dist_sq - req)
                    
            r_positive = r - 1e-4
            
            return np.concatenate([b_min_x, b_max_x, b_min_y, b_max_y, d_list, r_positive])

        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.01, 0.99)) # x
        for i in range(n):
            bounds.append((0.01, 0.99)) # y
        for i in range(n):
            bounds.append((0.005, 0.49)) # r

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < -0.01:
                opt_c = res.x[:2*n].reshape((n, 2))
                opt_r = res.x[2*n:]
                opt_c, opt_r = make_valid(opt_c, opt_r)
                score = np.sum(opt_r)
                if score > best_score and is_valid(opt_c, opt_r):
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_r
        except Exception:
        
            continue

    # Final polish / safety check
    best_centers, best_radii = make_valid(best_centers, best_radii)
    if not is_valid(best_centers, best_radii):
        return fallback_centers, fallback_radii

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
