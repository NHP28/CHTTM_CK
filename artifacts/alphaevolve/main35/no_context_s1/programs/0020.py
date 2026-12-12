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

    np.random.seed(42)
    
    seeds_to_try = [42, 123, 555, 777, 999]
    
    for seed_idx, seed in enumerate(seeds_to_try):
        if time.perf_counter() - start_time > time_budget * 0.45:
            break
            
        rng = np.random.default_rng(seed)
        
        # Start with well-spaced grid plus perturbation, or fully random depending on seed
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
            radii = rng.uniform(0.04, 0.09, size=n)
            centers = rng.uniform(0.15, 0.85, size=(n, 2))
        
        # Physics relaxation loop with adaptive growth
        steps = int(min(time_budget * 200, 1000))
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
                
            # Pairwise forces
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        overlap = min_dist - dist
                        if dist > 1e-6:
                            direction = diff / dist
                        else:
                            direction = rng.normal(size=2)
                            direction /= np.linalg.norm(direction)
                        fx[i] += direction[0] * overlap * 0.7
                        fy[i] += direction[1] * overlap * 0.7
                        fx[j] -= direction[0] * overlap * 0.7
                        fy[j] -= direction[1] * overlap * 0.7
                        
            centers[:, 0] += fx * 0.3
            centers[:, 1] += fy * 0.3
            
            # Grow radii slightly, faster if far from overlapping
            radii *= 1.003
            
            # Clip centers to valid bounds
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)

        # Refine using SLSQP optimization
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
                bounds.append((1e-4, 0.48))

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
                               options={'maxiter': 150, 'ftol': 1e-6, 'disp': False})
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

        # Ensure strict validity and scale up slightly if any slack exists, or down if overlapping
        for i in range(n):
            r = r_opt[i]
            c_opt[i, 0] = np.clip(c_opt[i, 0], r + 1e-9, 1 - r - 1e-9)
            c_opt[i, 1] = np.clip(c_opt[i, 1], r + 1e-9, 1 - r - 1e-9)

        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c_opt[i] - c_opt[j])
                min_dist = r_opt[i] + r_opt[j]
                if dist < min_dist:
                    factor = (dist / min_dist) * 0.99999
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
