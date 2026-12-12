"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Try multiple initial distributions (e.g. hexagonal-ish, jittered grid, random) and relax/optimize them
    best_centers = None
    best_radii = None
    best_score = -1.0

    np.random.seed(42)
    
    # Generate a few candidate seeds for initial configurations
    seeds_to_try = [42, 123, 999]
    
    for seed in seeds_to_try:
        if time.perf_counter() - start_time > time_budget * 0.4:
            break
            
        rng = np.random.default_rng(seed)
        
        # Initialize with variable radii to allow size hierarchy (some large, some small)
        radii = rng.uniform(0.03, 0.08, size=n)
        centers = rng.uniform(0.15, 0.85, size=(n, 2))
        
        # Physics relaxation loop
        steps = int(min(time_budget * 150, 800))
        for step in range(steps):
            if time.perf_counter() - start_time > time_budget * 0.5:
                break
                
            fx = np.zeros(n)
            fy = np.zeros(n)
            
            # Boundary forces
            for i in range(n):
                r = radii[i]
                x, y = centers[i]
                if x < r: fx[i] += (r - x) * 2.0
                if x > 1 - r: fx[i] -= (x - (1 - r)) * 2.0
                if y < r: fy[i] += (r - y) * 2.0
                if y > 1 - r: fy[i] -= (y - (1 - r)) * 2.0
                
            # Pairwise forces with distance weighting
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
                        # Push proportional to size/mass or equal
                        fx[i] += direction[0] * overlap * 0.6
                        fy[i] += direction[1] * overlap * 0.6
                        fx[j] -= direction[0] * overlap * 0.6
                        fy[j] -= direction[1] * overlap * 0.6
                        
            centers[:, 0] += fx * 0.4
            centers[:, 1] += fy * 0.4
            
            # Grow radii slightly, larger growth for smaller circles to balance
            radii *= 1.002
            
            # Clip centers to valid bounds
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)

        # Refine using SLSQP optimization if time permits
        remaining_time = time_budget - (time.perf_counter() - start_time)
        if remaining_time > 0.2:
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
                bounds.append((1e-4, 0.45))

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
                               options={'maxiter': 120, 'ftol': 1e-5, 'disp': False})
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
            c_opt[i, 0] = np.clip(c_opt[i, 0], r + 1e-8, 1 - r - 1e-8)
            c_opt[i, 1] = np.clip(c_opt[i, 1], r + 1e-8, 1 - r - 1e-8)

        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c_opt[i] - c_opt[j])
                min_dist = r_opt[i] + r_opt[j]
                if dist < min_dist:
                    factor = (dist / min_dist) * 0.9999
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
