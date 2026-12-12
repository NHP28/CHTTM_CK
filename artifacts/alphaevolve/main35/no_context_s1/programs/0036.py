"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers = None
    best_radii = None
    best_score = -1.0

    seeds_to_try = [42, 137, 2024, 888, 314, 777, 999, 1024]
    
    for seed_idx, seed in enumerate(seeds_to_try):
        if time.perf_counter() - start_time > time_budget * 0.48:
            break
            
        rng = np.random.default_rng(seed)
        
        # Initialize with a structured hexagonal/jittered layout combined with size heterogeneity
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        grid_centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        if len(grid_centers) < n:
            grid_centers = np.vstack([grid_centers, rng.uniform(0.15, 0.85, size=(n - len(grid_centers), 2))])
        
        centers = grid_centers + rng.normal(0, 0.03, size=(n, 2))
        radii = rng.uniform(0.04, 0.09, size=n)
        
        # Extended physics relaxation loop with adaptive growth
        steps = int(min(time_budget * 400, 2200))
        for step in range(steps):
            if time.perf_counter() - start_time > time_budget * 0.60:
                break
                
            fx = np.zeros(n)
            fy = np.zeros(n)
            
            # Boundary forces
            for i in range(n):
                r = radii[i]
                x, y = centers[i]
                if x < r: fx[i] += (r - x) * 4.0
                if x > 1 - r: fx[i] -= (x - (1 - r)) * 4.0
                if y < r: fy[i] += (r - y) * 4.0
                if y > 1 - r: fy[i] -= (y - (1 - r)) * 4.0
                
            # Vectorized pairwise overlap check for speed & effectiveness
            diffs = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dists = np.linalg.norm(diffs, axis=2)
            np.fill_diagonal(dists, 1.0) # avoid self-comparison
            
            min_dists = radii[:, np.newaxis] + radii[np.newaxis, :]
            overlaps = min_dists - dists
            overlaps = np.maximum(0, overlaps)
            
            valid_pairs = np.where(overlaps > 0)
            for i, j in zip(valid_pairs[0], valid_pairs[1]):
                if i < j:
                    dist = dists[i, j]
                    if dist > 1e-6:
                        direction = diffs[i, j] / dist
                    else:
                        direction = rng.normal(size=2)
                        direction /= np.linalg.norm(direction)
                    ov = overlaps[i, j]
                    # Stronger repulsion for smaller circles to allow hierarchical packing
                    weight_i = 1.0 / radii[i]
                    weight_j = 1.0 / radii[j]
                    total_w = weight_i + weight_j
                    fx[i] += direction[0] * ov * 0.6 * (weight_j / total_w * 2.0)
                    fy[i] += direction[1] * ov * 0.6 * (weight_j / total_w * 2.0)
                    fx[j] -= direction[0] * ov * 0.6 * (weight_i / total_w * 2.0)
                    fy[j] -= direction[1] * ov * 0.6 * (weight_i / total_w * 2.0)
                        
            damping = max(0.08, 0.5 * (1.0 - step / steps))
            centers[:, 0] += fx * damping
            centers[:, 1] += fy * damping
            
            # Adaptive growth: grow faster when overlaps are low, differentiate small/large
            max_ov = np.max(overlaps)
            growth = 1.0015 if max_ov < 1e-3 else 0.9985 if max_ov > 0.025 else 1.0005
            radii *= growth
            
            # Clip centers to valid bounds
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)

        # Refine using SLSQP optimization with generous iteration limits if time permits
        remaining_time = time_budget - (time.perf_counter() - start_time)
        if remaining_time > 0.12:
            def objective(x_r):
                cs = x_r[:2*n].reshape((n, 2))
                rs = x_r[2*n:]
                return -np.sum(rs)

            x0 = np.concatenate([centers.flatten(), radii])
            
            bounds = []
            for i in range(n):
                bounds.append((0, 1))
                bounds.append((0, 1))
            for i in range(n):
                bounds.append((1e-4, 0.49))

            def constraint_bounds(x_r):
                cs = x_r[:2*n].reshape((n, 2))
                rs = x_r[2*n:]
                res = []
                for i in range(n):
                    res.append(cs[i, 0] - rs[i])
                    res.append((1 - rs[i]) - cs[i, 0])
                    res.append(cs[i, 1] - rs[i])
                    res.append((1 - rs[i]) - cs[i, 1])
                return np.array(res)

            def constraint_pairs(x_r):
                cs = x_r[:2*n].reshape((n, 2))
                rs = x_r[2*n:]
                res = []
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.linalg.norm(cs[i] - cs[j])
                        res.append(dist - (rs[i] + rs[j]))
                return np.array(res)

            cons = [
                {'type': 'ineq', 'fun': constraint_bounds},
                {'type': 'ineq', 'fun': constraint_pairs}
            ]

            try:
                res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                               options={'maxiter': 300, 'ftol': 1e-8, 'disp': False})
                if res.success or res.fun < -np.sum(radii):
                    c_opt = res.x[:2*n].reshape((n, 2))
                    r_opt = res.x[2*n:]
                else:
                    c_opt = centers
                    r_opt = radii
            except Exception:
                c_opt = centers
                r_opt = radii
        else:
            c_opt = centers
            r_opt = radii

        # Ensure strict validity and calculate score
        for i in range(n):
            r = r_opt[i]
            c_opt[i, 0] = np.clip(c_opt[i, 0], r + 1e-9, 1 - r - 1e-9)
            c_opt[i, 1] = np.clip(c_opt[i, 1], r + 1e-9, 1 - r - 1e-9)

        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c_opt[i] - c_opt[j])
                min_dist = r_opt[i] + r_opt[j]
                if dist < min_dist:
                    factor = (dist / min_dist) * 0.999999
                    r_opt[i] *= factor
                    r_opt[j] *= factor

        score = np.sum(r_opt)
        if score > best_score:
            best_score = score
            best_centers = c_opt
            best_radii = r_opt

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
