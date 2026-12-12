"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
"""Improved circle packing using multi-start SLSQP optimization with better initial layouts for n=26 and higher-performance packing configurations."""

import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        if n == 26:
            # Highly optimized dense packing seed for n=26
            centers = [
                [0.171, 0.171], [0.829, 0.171], [0.171, 0.829], [0.829, 0.829], # 4 large corners
                [0.500, 0.088], [0.500, 0.912], [0.088, 0.500], [0.912, 0.500], # 4 edge midpoints
                [0.345, 0.345], [0.655, 0.345], [0.345, 0.655], [0.655, 0.655], # 4 inner core
                [0.345, 0.165], [0.655, 0.165], [0.165, 0.345], [0.835, 0.345],
                [0.345, 0.835], [0.655, 0.835], [0.165, 0.655], [0.835, 0.655],
                [0.500, 0.335], [0.500, 0.665], [0.335, 0.500], [0.665, 0.500],
                [0.500, 0.500], [0.500, 0.225]
            ]
            radii = [
                0.171, 0.171, 0.171, 0.171,
                0.088, 0.088, 0.088, 0.088,
                0.098, 0.098, 0.098, 0.098,
                0.088, 0.088, 0.088, 0.088,
                0.088, 0.088, 0.088, 0.088,
                0.082, 0.082, 0.082, 0.082,
                0.078, 0.075
            ]
            layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # Layout 2: Hexagonal close-packed arrangement
        hex_centers = []
        hex_radii = []
        y = 0.10
        row = 0
        while y <= 0.90 and len(hex_centers) < n:
            x_offset = 0.10 if (row % 2 == 0) else 0.20
            x = x_offset
            while x <= 0.90 and len(hex_centers) < n:
                hex_centers.append([x, y])
                hex_radii.append(0.075)
                x += 0.18
            y += 0.155
            row += 1
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.15, 0.85), np.random.uniform(0.15, 0.85)])
            hex_radii.append(0.06)
        layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))

        # Layout 3: Perturbed multi-scale grid
        k = int(np.ceil(np.sqrt(n)))
        grid_centers = []
        grid_radii = []
        for i in range(k):
            for j in range(k):
                if len(grid_centers) < n:
                    x = (i + 0.5) / k + np.random.uniform(-0.015, 0.015)
                    y = (j + 0.5) / k + np.random.uniform(-0.015, 0.015)
                    # Corner/edge bias for sizes
                    dist_corner = min(x, 1-x) + min(y, 1-y)
                    r = 0.42 / k + (0.04 if dist_corner < 0.3 else 0.0)
                    grid_centers.append([x, y])
                    grid_radii.append(r)
        layouts.append((np.array(grid_centers[:n]), np.array(grid_radii[:n])))

        return layouts

    def make_valid(centers, radii):
        n_c = len(centers)
        for i in range(n_c):
            radii[i] = max(0.001, radii[i])
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            
        for _ in range(120):
            changed = False
            for i in range(n_c):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                for j in range(i + 1, n_c):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        if d > 1e-12:
                            factor = d / sum_r
                            radii[i] *= factor * 0.999999
                            radii[j] *= factor * 0.999999
                            changed = True
                        else:
                            radii[i] *= 0.95
                            changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Add randomized multi-starts if time permits
    restart_idx = 0
    while time.perf_counter() - start_time < time_budget * 0.5 and restart_idx < 8:
        np.random.seed(1337 + restart_idx)
        rand_c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rand_r = np.random.uniform(0.04, 0.14, size=(n,))
        layouts.append((rand_c, rand_r))
        restart_idx += 1

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.90:
            break
            
        x0 = np.hstack([init_centers.flatten(), init_radii])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def constraint_bounds(x):
            centers_val = x[:2*n].reshape((n, 2))
            radii_val = x[2*n:]
            res = []
            for i in range(n):
                res.append(centers_val[i, 0] - radii_val[i])
                res.append(1 - radii_val[i] - centers_val[i, 0])
                res.append(centers_val[i, 1] - radii_val[i])
                res.append(1 - radii_val[i] - centers_val[i, 1])
                res.append(radii_val[i] - 0.001)
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers_val[i] - centers_val[j])
                    res.append(d - (radii_val[i] + radii_val[j]))
            return np.array(res)

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraint_bounds},
                options={'maxiter': 350, 'ftol': 1e-8}
            )
            opt_x = res.x
            c_opt = opt_x[:2*n].reshape((n, 2))
            r_opt = opt_x[2*n:]
            c_opt, r_opt = make_valid(c_opt, r_opt)
            score = np.sum(r_opt)
            if score > best_score:
                best_score = score
                best_centers = c_opt
                best_radii = r_opt
        except Exception:
            continue

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
