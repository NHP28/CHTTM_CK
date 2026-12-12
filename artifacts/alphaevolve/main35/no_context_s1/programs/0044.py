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

    seeds_to_try = [42, 137, 2024, 888, 314, 777, 999, 1234]
    
    for seed_idx, seed in enumerate(seeds_to_try):
        if time.perf_counter() - start_time > time_budget * 0.45:
            break
            
        rng = np.random.default_rng(seed)
        
        if seed_idx == 0:
            k = int(np.ceil(np.sqrt(n)))
            r_init = 0.4 / k
            centers = []
            for i in range(k):
                for j in range(k):
                    if len(centers) < n:
                        centers.append([(i + 0.5) / k + rng.uniform(-0.03, 0.03), (j + 0.5) / k + rng.uniform(-0.03, 0.03)])
            centers = np.array(centers)
            radii = np.full(n, r_init * rng.uniform(0.8, 1.2, size=n))
        else:
            radii = rng.uniform(0.04, 0.08, size=n)
            centers = rng.uniform(0.12, 0.88, size=(n, 2))
        
        # Extended physics relaxation loop with adaptive growth
        steps = int(min(time_budget * 350, 1800))
        for step in range(steps):
            if time.perf_counter() - start_time > time_budget * 0.55:
                break
                
            fx = np.zeros(n)
            fy = np.zeros(n)
            
            # Boundary forces
            for i in range(n):
                r = radii[i]
                x, y = centers[i]
                if x < r: fx[i] += (r - x) * 3.0
                if x > 1 - r: fx[i] -= (x - (1 - r)) * 3.0
                if y < r: fy[i] += (r - y) * 3.0
                if y > 1 - r: fy[i] -= (y - (1 - r)) * 3.0
                
            # Vectorized pairwise overlap check for speed & effectiveness
            diffs = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dists = np.linalg.norm(diffs, axis=2)
            np.fill_diagonal(dists, 1.0) # avoid self-comparison
            
            min_dists = radii[:, np.newaxis] + radii[np.newaxis, :]
            overlaps = min_dists - dists
            overlaps = np.maximum(0, overlaps)
            
            # Apply repulsive forces (vectorized over pairs or batched)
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
                    fx[i] += direction[0] * ov * 0.5
                    fy[i] += direction[1] * ov * 0.5
                    fx[j] -= direction[0] * ov * 0.5
                    fy[j] -= direction[1] * ov * 0.5
                        
            damping = max(0.1, 0.5 * (1.0 - step / steps))
            centers[:, 0] += fx * damping
            centers[:, 1] += fy * damping
            
            # Adaptive growth: grow faster when overlaps are low
            max_ov = np.max(overlaps)
            growth = 1.0012 if max_ov < 1e-3 else 0.999 if max_ov > 0.02 else 1.0004
            radii *= growth
            
            # Clip centers to valid bounds
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)

        # Refine using SLSQP optimization with generous iteration limits if time permits
        remaining_time = time_budget - (time.perf_counter() - start_time)
        if remaining_time > 0.15:
            def objective(x_r):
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

    if best_centers is not None:
        return best_centers, best_radii

    # Fallback to safe grid if needed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / (k + 0.5)
    centers = np.array([[(i + 0.7) / (k + 0.5), (j + 0.7) / (k + 0.5)] for i in range(k) for j in range(k)][:n])
    centers = np.clip(centers, r, 1 - r)
    radii = np.full(n, r * 0.95)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
