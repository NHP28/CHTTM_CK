"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(centers, radii):
        # Enforce boundary constraints
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            radii[i] = max(radii[i], 1e-4)
        
        # Enforce non-overlap and shrink if needed
        for _ in range(5):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    r_sum = radii[i] + radii[j]
                    if d < r_sum:
                        factor = d / r_sum
                        radii[i] *= factor * 0.999
                        radii[j] *= factor * 0.999
                        changed = True
            if not changed:
                break
        
        # Final boundary safety
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0] - 1e-9, 1.0 - centers[i, 0] - 1e-9, 
                           centers[i, 1] - 1e-9, 1.0 - centers[i, 1] - 1e-9)
            radii[i] = max(radii[i], 1e-6)
        return centers, radii

    def get_initial_configs():
        configs = []
        
        # 1. Grid based with slight size variation
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        c = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r * 0.9)
        # Make some corners/centers larger/smaller
        for i in range(n):
            if i % 2 == 0:
                rad[i] *= 1.2
            else:
                rad[i] *= 0.8
        configs.append((c, rad))
        
        # 2. Hexagonal-ish layout
        c_list = []
        rad_list = []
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
                c_list.append([x, y])
                rad_list.append(min(x, 1-x, y, 1-y) * 0.4 + 0.05)
                idx += 1
        if len(c_list) == n:
            configs.append((np.array(c_list), np.array(rad_list)))

        # 3. Random valid-ish layout with larger circles near corners
        np.random.seed(42)
        c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rad = np.full(n, 0.05)
        # place some specifically in corners
        if n >= 4:
            c[0] = [0.15, 0.15]
            c[1] = [0.85, 0.15]
            c[2] = [0.15, 0.85]
            c[3] = [0.85, 0.85]
            rad[0:4] = 0.12
        configs.append((c, rad))

        return configs

    best_centers = None
    best_radii = None
    best_score = -1.0

    configs = get_initial_configs()
    
    # Objective: maximize sum of radii -> minimize negative sum of radii
    def objective(x):
        radii = x[2*n:]
        return -np.sum(radii)

    # Constraints
    # 1. distance(c_i, c_j) >= r_i + r_j -> d - r_i - r_j >= 0
    # 2. x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
    def constraint_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Boundary constraints
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - centers[i, 0] - radii[i])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - centers[i, 1] - radii[i])
            cons.append(radii[i] - 1e-5) # radius positive
            
        # Overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                cons.append(d - radii[i] - radii[j])
                
        return np.array(cons)

    for c_init, r_init0 in configs:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        c_init, r_init0 = make_valid(c_init, r_init0)
        x0 = np.concatenate([c_init.flatten(), r_init0])
        
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraint_func},
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-5}
            )
            
            if res.success or res.status in [0, 4]: # 4 is maxiter reached, often still valid
                centers = res.x[:2*n].reshape((n, 2))
                radii = res.x[2*n:]
                centers, radii = make_valid(centers, radii)
                
                # Check validity strictly
                valid = True
                for i in range(n):
                    if not (radii[i] <= centers[i,0] <= 1 - radii[i] and radii[i] <= centers[i,1] <= 1 - radii[i]):
                        valid = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-8:
                            valid = False
                            
                if valid:
                    score = np.sum(radii)
                    if score > best_score:
                        best_score = score
                        best_centers = centers.copy()
                        best_radii = radii.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.8)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
