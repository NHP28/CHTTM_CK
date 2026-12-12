"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse initial configurations
    configs = []
    
    # 1. Grid layout with varying radii (larger in corners/center, smaller elsewhere)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    centers_grid = np.array([[(2 * i + 1) / (2 * k), (2 * j + 1) / (2 * k)] for i in range(k) for j in range(k)][:n])
    # Vary radii based on distance from center or corners
    radii_grid = np.full(n, r_base * 0.9)
    for i in range(n):
        cx, cy = centers_grid[i]
        # Make corners slightly larger
        dist_corner = min(cx, 1-cx) + min(cy, 1-cy)
        if dist_corner < 0.4:
            radii_grid[i] = r_base * 1.15
        else:
            radii_grid[i] = r_base * 0.85
    configs.append((centers_grid, radii_grid))
    
    # 2. Hexagonal-like structured layout
    centers_hex = []
    radii_hex = []
    # Place some larger circles at corners and edges
    # Corners
    corner_r = 0.12
    corner_centers = np.array([
        [corner_r, corner_r],
        [1-corner_r, corner_r],
        [corner_r, 1-corner_r],
        [1-corner_r, 1-corner_r]
    ])
    for c in corner_centers:
        centers_hex.append(c)
        radii_hex.append(corner_r)
    
    # Fill remaining with a regular smaller grid
    rem = n - len(centers_hex)
    if rem > 0:
        kk = int(np.ceil(np.sqrt(rem)))
        step = 1.0 / (kk + 1)
        for i in range(kk):
            for j in range(kk):
                if len(centers_hex) < n:
                    x = (i + 1) * step
                    y = (j + 1) * step
                    # Check distance from corners
                    if all(np.linalg.norm([x - cc[0], y - cc[1]]) > corner_r + 0.08 for cc in corner_centers):
                        centers_hex.append([x, y])
                        radii_hex.append(0.07)
    
    # If still not n, pad or trim
    while len(centers_hex) < n:
        centers_hex.append([0.5, 0.5])
        radii_hex.append(0.05)
    centers_hex = np.array(centers_hex[:n])
    radii_hex = np.array(radii_hex[:n])
    configs.append((centers_hex, radii_hex))
    
    # 3. Random / perturbed layout
    np.random.seed(42)
    centers_rand = np.random.uniform(0.15, 0.85, size=(n, 2))
    radii_rand = np.full(n, 0.06)
    configs.append((centers_rand, radii_rand))

    best_packing = None
    best_score = -1.0

    for centers_init, radii_init in configs:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        x0 = np.hstack([centers_init.flatten(), radii_init])
        
        # Constraints: 
        # 1. Box constraints: r <= x <= 1-r, r <= y <= 1-r
        # 2. Non-overlap: dist(i, j) >= r_i + r_j
        
        def objective(x):
            return -np.sum(x[2*n:])  # maximize sum of radii

        cons = []
        # Box constraints
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
            # r_i > 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.01})

        # Non-overlap constraints
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            cons.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: (
                    (x[i] - x[j])**2 + (x[n + i] - x[n + j])**2 - (x[2*n + i] + x[2*n + j])**2
                )
            })

        bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons, bounds=bounds, 
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                
                # Ensure strict feasibility by slightly shrinking radii if needed
                valid = True
                for i in range(n):
                    if c_opt[i, 0] - r_opt[i] < 0 or c_opt[i, 0] + r_opt[i] > 1 or \
                       c_opt[i, 1] - r_opt[i] < 0 or c_opt[i, 1] + r_opt[i] > 1:
                        valid = False
                for i, j in pairs:
                    if np.linalg.norm(c_opt[i] - c_opt[j]) < r_opt[i] + r_opt[j] - 1e-8:
                        r_opt[i] *= 0.99
                        r_opt[j] *= 0.99

                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        centers, radii = best_packing
    else:
        centers, radii = centers_grid, radii_grid

    # Final safety scaling to guarantee absolute validity with 1e-9 tolerance
    for _ in range(5):
        valid = True
        for i in range(n):
            if centers[i, 0] - radii[i] < 0 or centers[i, 0] + radii[i] > 1 or \
               centers[i, 1] - radii[i] < 0 or centers[i, 1] + radii[i] > 1:
                valid = False
                radii[i] *= 0.999
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] + 1e-9:
                    valid = False
                    radii[i] *= 0.999
                    radii[i] *= 0.999
        if valid:
            break

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
