"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _build_initial_layouts(n):
    layouts = []
    
    # Layout 1: Perturbed grid with power-law size variation
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    centers_grid = []
    radii_grid = []
    for i in range(k):
        for j in range(k):
            if len(centers_grid) < n:
                x = (2 * i + 1) * (0.5 / k)
                y = (2 * j + 1) * (0.5 / k)
                centers_grid.append([x, y])
                radii_grid.append(r_base)
    layouts.append((np.array(centers_grid), np.array(radii_grid)))

    # Layout 2: Hexagonal-ish packing
    centers_hex = []
    radii_hex = []
    rows = int(np.ceil(np.sqrt(n * 1.1)))
    cols = int(np.ceil(n / rows))
    idx = 0
    for r_idx in range(rows):
        y = (r_idx + 0.5) / rows
        offset = 0.5 / cols if r_idx % 2 == 1 else 0.0
        for c_idx in range(cols):
            if idx >= n:
                break
            x = (c_idx + 0.5) / cols + offset
            if x > 1.0:
                x -= 1.0
            centers_hex.append([x, y])
            radii_hex.append(0.35 / max(rows, cols))
            idx += 1
    if len(centers_hex) == n:
        layouts.append((np.array(centers_hex), np.array(radii_hex)))

    # Layout 3: Center-heavy layout
    centers_ch = []
    radii_ch = []
    for i in range(n):
        angle = 2 * np.pi * i / n
        dist = 0.25 * (1.0 - (i / n) ** 0.5)
        x = 0.5 + dist * np.cos(angle)
        y = 0.5 + dist * np.sin(angle)
        centers_ch.append([np.clip(x, 0.1, 0.9), np.clip(y, 0.1, 0.9)])
        radii_ch.append(0.08)
    layouts.append((np.array(centers_ch), np.array(radii_ch)))

    return layouts

def _enforce_bounds_and_feasibility(centers, radii):
    n = len(radii)
    # Ensure non-negative radii and containment in unit square
    radii = np.maximum(radii, 1e-4)
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
    
    # Shrink overlapping pairs
    for _ in range(5):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    if dist > 1e-8:
                        overlap = min_dist - dist
                        dir_vec = (centers[j] - centers[i]) / dist
                        centers[i] -= dir_vec * (overlap * 0.5)
                        centers[j] += dir_vec * (overlap * 0.5)
                    # Clip to bounds
                    centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
                    centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
                    centers[j, 0] = np.clip(centers[j, 0], radii[j], 1.0 - radii[j])
                    centers[j, 1] = np.clip(centers[j, 1], radii[j], 1.0 - radii[j])
                    changed = True
        if not changed:
            break
    return centers, radii

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    time_limit = time_budget * 0.85

    layouts = _build_initial_layouts(n)
    
    best_centers = None
    best_radii = None
    best_score = -1.0

    def objective(x):
        return -np.sum(x[2*n:])

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_limit:
            break
        
        init_centers, init_radii = _enforce_bounds_and_feasibility(init_centers, init_radii)
        x0 = np.concatenate([init_centers[:, 0], init_centers[:, 1], init_radii])

        # Constraints
        cons = []
        # Containment constraints
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[idx] - x[2*n + idx]}) # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[idx] - x[2*n + idx]}) # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[n + idx] - x[2*n + idx]}) # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[n + idx] - x[2*n + idx]}) # 1 - y_i - r_i >= 0

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def overlap_constr(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    return np.sqrt(dx*dx + dy*dy + 1e-12) - (x[2*n + i] + x[2*n + j])
                cons.append({'type': 'ineq', 'fun': overlap_constr})

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, 
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                centers_cand = np.column_stack([res.x[:n], res.x[n:2*n]])
                radii_cand = res.x[2*n:]
                centers_cand, radii_cand = _enforce_bounds_and_feasibility(centers_cand, radii_cand)
                
                # Verify validity strictly
                valid = True
                score = np.sum(radii_cand)
                for i in range(n):
                    r_i = radii_cand[i]
                    x_i, y_i = centers_cand[i]
                    if r_i <= 0 or x_i - r_i < -1e-9 or x_i + r_i > 1.0 + 1e-9 or y_i - r_i < -1e-9 or y_i + r_i > 1.0 + 1e-9:
                        valid = False
                        break
                    for j in range(i + 1, n):
                        if np.linalg.norm(centers_cand[i] - centers_cand[j]) < (radii_cand[i] + radii_cand[j]) - 1e-9:
                            valid = False
                            break
                    if not valid:
                        break

                if valid and score > best_score:
                    best_score = score
                    best_centers = centers_cand.copy()
                    best_radii = radii_cand.copy()
        except Exception:
            continue

    # Fallback if optimization didn't produce anything
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * (0.5 / k), (2 * j + 1) * (0.5 / k)] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
