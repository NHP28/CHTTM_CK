"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse initial guesses
    def get_initial_guess(strategy_idx):
        np.random.seed(42 + strategy_idx)
        if strategy_idx == 0:
            # Grid with varied sizes
            k = int(np.ceil(np.sqrt(n)))
            r_base = 0.5 / k
            centers = []
            radii = []
            for i in range(k):
                for j in range(k):
                    if len(centers) < n:
                        centers.append([(2 * i + 1) * r_base, (2 * j + 1) * r_base])
                        # Vary radii slightly
                        radii.append(r_base * (0.8 + 0.4 * ((i + j) % 2)))
            centers = np.array(centers[:n])
            radii = np.array(radii[:n])
        elif strategy_idx == 1:
            # Hexagonal-like offset rows
            centers = []
            radii = []
            rows = int(np.ceil(np.sqrt(n)))
            cols = int(np.ceil(n / rows))
            r_base = 0.4 / max(rows, cols)
            idx = 0
            for i in range(rows):
                offset = r_base * (i % 2)
                for j in range(cols):
                    if idx < n:
                        x = offset + (2 * j + 1) * r_base
                        y = (2 * i + 1) * r_base * 0.866
                        # Ensure inside
                        x = np.clip(x, r_base, 1 - r_base)
                        y = np.clip(y, r_base, 1 - r_base)
                        centers.append([x, y])
                        radii.append(r_base * (0.9 + 0.2 * np.random.rand()))
                        idx += 1
            centers = np.array(centers)
            radii = np.array(radii)
        else:
            # Random jittered configuration with larger bounds
            centers = np.random.uniform(0.2, 0.8, size=(n, 2))
            radii = np.random.uniform(0.03, 0.1, size=n)
            
        # Ensure inside box initially
        for i in range(n):
            radii[i] = np.clip(radii[i], 0.01, 0.4)
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            
        return np.hstack([centers.flatten(), radii])

    best_val = -1.0
    best_centers = None
    best_radii = None

    # Constraints and Objective for SLSQP
    def objective(x):
        return -np.sum(x[2*n:])

    def constraint_containment_and_overlap(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # Containment constraints: r_i <= c_i <= 1 - r_i  ->  c_i - r_i >= 0, 1 - r_i - c_i >= 0
        # Overlap constraints: dist(c_i, c_j) >= r_i + r_j  ->  dist^2 - (r_i + r_j)^2 >= 0
        
        consts = []
        # Containment
        for i in range(n):
            consts.append(centers[i, 0] - radii[i])
            consts.append(1 - radii[i] - centers[i, 0])
            consts.append(centers[i, 1] - radii[i])
            consts.append(1 - radii[i] - centers[i, 1])
            consts.append(radii[i] - 1e-4) # min radius
            
        # Overlap
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist_sq = dx*dx + dy*dy
                min_dist = radii[i] + radii[j]
                consts.append(dist_sq - min_dist*min_dist)
                
        return np.array(consts)

    # Run optimization over a few strategies / restarts within time limit
    strategy = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        x0 = get_initial_guess(strategy)
        strategy += 1
        
        # Bounds for variables: centers in [0, 1], radii in [0, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-4, 0.5)] * n
        
        cons = {'type': 'ineq', 'fun': constraint_containment_and_overlap}
        
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 300, 'ftol': 1e-6})
            
            if res.success or res.fun < 0:
                val = -res.fun
                if val > best_val:
                    # Verify validity strictly
                    sol_c = res.x[:2*n].reshape((n, 2))
                    sol_r = res.x[2*n:]
                    
                    # Check validity with tolerance
                    valid = True
                    for i in range(n):
                        if sol_r[i] <= 0 or sol_c[i, 0] < sol_r[i] - 1e-9 or sol_c[i, 0] > 1 - sol_r[i] + 1e-9:
                            valid = False
                        if sol_c[i, 1] < sol_r[i] - 1e-9 or sol_c[i, 1] > 1 - sol_r[i] + 1e-9:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            dist = np.linalg.norm(sol_c[i] - sol_c[j])
                            if dist < sol_r[i] + sol_r[j] - 1e-9:
                                valid = False
                                
                    if valid and np.sum(sol_r) > best_val:
                        best_val = np.sum(sol_r)
                        best_centers = sol_c.copy()
                        best_radii = sol_r.copy()
        except Exception:
            pass
            
        if strategy > 5 and best_val > 0:
            break

    if best_centers is None:
        # Fallback to simple valid grid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safety shrink to guarantee absolute validity under 1e-9 tolerance
    for _ in range(3):
        for i in range(n):
            best_radii[i] = min(best_radii[i], best_centers[i, 0], 1 - best_centers[i, 0],
                                          best_centers[i, 1], 1 - best_centers[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(best_centers[i] - best_centers[j])
                r_sum = best_radii[i] + best_radii[j]
                if dist < r_sum:
                    factor = dist / r_sum * 0.9999999
                    best_radii[i] *= factor
                    best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
