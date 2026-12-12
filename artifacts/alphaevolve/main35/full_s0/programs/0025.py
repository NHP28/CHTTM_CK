"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
"""Improved circle packing using multi-start SLSQP optimization with better initial layouts for n=26 and robust repair."""

import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        if n == 26:
            centers = [
                # 4 corners (very large)
                [0.175, 0.175], [0.825, 0.175], [0.175, 0.825], [0.825, 0.825],
                # 4 edge midpoints
                [0.5, 0.09], [0.5, 0.91], [0.09, 0.5], [0.91, 0.5],
                # Inner ring
                [0.35, 0.35], [0.65, 0.35], [0.35, 0.65], [0.65, 0.65],
                [0.35, 0.17], [0.65, 0.17], [0.17, 0.35], [0.83, 0.35],
                [0.35, 0.83], [0.65, 0.83], [0.17, 0.65], [0.83, 0.65],
                # Center / remaining filling
                [0.5, 0.34], [0.5, 0.66], [0.34, 0.5], [0.66, 0.5],
                [0.50, 0.50], [0.50, 0.23]
            ]
            radii = [
                0.175, 0.175, 0.175, 0.175,
                0.09, 0.09, 0.09, 0.09,
                0.10, 0.10, 0.10, 0.10,
                0.09, 0.09, 0.09, 0.09,
                0.09, 0.09, 0.09, 0.09,
                0.08, 0.08, 0.08, 0.08,
                0.075, 0.075
            ]
            layouts.append((np.array(centers[:n], dtype=float), np.array(radii[:n], dtype=float)))

            # Second specialized asymmetric layout for n=26 with larger corner/edge mix
            centers2 = [
                [0.18, 0.18], [0.82, 0.18], [0.18, 0.82], [0.82, 0.82],
                [0.5, 0.08], [0.5, 0.92], [0.08, 0.5], [0.92, 0.5],
                [0.35, 0.35], [0.65, 0.35], [0.35, 0.65], [0.65, 0.65],
                [0.35, 0.18], [0.65, 0.18], [0.18, 0.35], [0.82, 0.35],
                [0.35, 0.82], [0.65, 0.82], [0.18, 0.65], [0.82, 0.65],
                [0.5, 0.21], [0.5, 0.79], [0.21, 0.5], [0.79, 0.5],
                [0.5, 0.5], [0.5, 0.37]
            ]
            radii2 = [
                0.18, 0.18, 0.18, 0.18,
                0.08, 0.08, 0.08, 0.08,
                0.09, 0.09, 0.09, 0.09,
                0.085, 0.085, 0.085, 0.085,
                0.085, 0.085, 0.085, 0.085,
                0.075, 0.075, 0.075, 0.075,
                0.07, 0.07
            ]
            layouts.append((np.array(centers2[:n], dtype=float), np.array(radii2[:n], dtype=float)))

        # Layout 3: Hexagonal packed rows
        hex_centers = []
        hex_radii = []
        y = 0.12
        row = 0
        while y <= 0.88 and len(hex_centers) < n:
            x_offset = 0.12 if (row % 2 == 0) else 0.22
            x = x_offset
            while x <= 0.88 and len(hex_centers) < n:
                hex_centers.append([x, y])
                hex_radii.append(0.08)
                x += 0.20
            y += 0.17
            row += 1
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            hex_radii.append(0.06)
        layouts.append((np.array(hex_centers[:n], dtype=float), np.array(hex_radii[:n], dtype=float)))

        # Layout 4: Perturbed grid with variable sizes
        k = int(np.ceil(np.sqrt(n)))
        grid_centers = []
        grid_radii = []
        for i in range(k):
            for j in range(k):
                if len(grid_centers) < n:
                    x = (i + 0.5) / k + np.random.uniform(-0.02, 0.02)
                    y = (j + 0.5) / k + np.random.uniform(-0.02, 0.02)
                    r = 0.45 / k
                    grid_centers.append([x, y])
                    grid_radii.append(r)
        layouts.append((np.array(grid_centers[:n], dtype=float), np.array(grid_radii[:n], dtype=float)))

        return layouts

    def make_valid(centers, radii):
        n_c = len(centers)
        for i in range(n_c):
            radii[i] = max(1e-6, radii[i])
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            
        for _ in range(250):
            changed = False
            for i in range(n_c):
                max_r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                if radii[i] > max_r:
                    radii[i] = max_r
                    changed = True
                for j in range(i + 1, n_c):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        if d > 1e-12:
                            # scale down radii proportionally to satisfy distance constraint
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
    
    # Add randomized restarts if time permits
    restart_idx = 0
    while time.perf_counter() - start_time < time_budget * 0.5 and restart_idx < 8:
        np.random.seed(100 + restart_idx)
        rand_c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rand_r = np.random.uniform(0.04, 0.12, size=(n,))
        layouts.append((rand_c, rand_r))
        restart_idx += 1

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.9:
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
                res.append(radii_val[i] - 1e-6)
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
                options={'maxiter': 400, 'ftol': 1e-8}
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
