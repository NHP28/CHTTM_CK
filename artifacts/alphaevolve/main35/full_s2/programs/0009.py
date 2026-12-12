"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_initial_layouts(n):
        layouts = []

        # Layout 1: Hexagonal / staggered close-packed grid
        cols = 6
        rows = int(np.ceil(n / cols))
        centers1 = []
        radii1 = []
        r_est = 0.38 / max(cols, rows)
        idx = 0
        for r in range(rows):
            y = (r + 0.5) / rows
            offset = 0.5 / cols if (r % 2 == 1) else 0.0
            for c in range(cols):
                if idx >= n:
                    break
                x = (c + 0.5 + offset) / cols
                x = np.clip(x, r_est, 1.0 - r_est)
                y = np.clip(y, r_est, 1.0 - r_est)
                centers1.append([x, y])
                dist_center = np.hypot(x - 0.5, y - 0.5)
                radii1.append(r_est * (1.15 - 0.35 * dist_center))
                idx += 1
        if len(centers1) == n:
            layouts.append((np.array(centers1), np.array(radii1)))

        # Layout 2: Concentric rings + center
        centers2 = []
        radii2 = []
        centers2.append([0.5, 0.5])
        radii2.append(0.19)
        
        num_inner = min(6, n - 1)
        for i in range(num_inner):
            angle = 2 * np.pi * i / num_inner
            r_dist = 0.29
            x = 0.5 + r_dist * np.cos(angle)
            y = 0.5 + r_dist * np.sin(angle)
            centers2.append([x, y])
            radii2.append(0.13)
            
        while len(centers2) < n:
            angle = 2 * np.pi * len(centers2) / (n - len(centers2) + 7)
            r_dist = 0.43
            x = np.clip(0.5 + r_dist * np.cos(angle), 0.1, 0.9)
            y = np.clip(0.5 + r_dist * np.sin(angle), 0.1, 0.9)
            centers2.append([x, y])
            radii2.append(0.08)
        layouts.append((np.array(centers2), np.array(radii2)))

        # Layout 3: Asymmetric / corners heavy
        centers3 = []
        radii3 = []
        corners = [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.5, 0.2], [0.5, 0.8], [0.2, 0.5], [0.8, 0.5]]
        for c in corners[:min(n, len(corners))]:
            centers3.append(c)
            radii3.append(0.15)
        while len(centers3) < n:
            x = np.random.uniform(0.15, 0.85)
            y = np.random.uniform(0.15, 0.85)
            centers3.append([x, y])
            radii3.append(0.09)
        layouts.append((np.array(centers3), np.array(radii3)))

        return layouts

    def objective(x):
        return -np.sum(x[2*n:])

    def make_constraints(n):
        cons = []
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})

        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: (x[i] - x[j])**2 + (x[n + i] - x[n + j])**2 - (x[2*n + i] + x[2*n + j])**2
                })
        return cons

    constraints = make_constraints(n)
    layouts = get_initial_layouts(n)

    # Fallback valid packing
    fallback_centers, fallback_radii = layouts[0]
    fallback_radii = np.clip(fallback_radii, 0.01, 0.08)
    for i in range(n):
        fallback_radii[i] = min(fallback_radii[i], fallback_centers[i, 0], 1.0 - fallback_centers[i, 0],
                                fallback_centers[i, 1], 1.0 - fallback_centers[i, 1]) * 0.95

    best_centers = fallback_centers
    best_radii = fallback_radii
    best_score = np.sum(best_radii)

    for layout_idx, (centers_init, radii_init) in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.65:
            break

        x0 = np.concatenate([centers_init[:, 0], centers_init[:, 1], radii_init])
        for i in range(n):
            x0[2*n + i] = max(0.01, min(x0[2*n + i], 0.22))

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints,
                           options={'maxiter': 300, 'ftol': 1e-8})
            
            cand_x = res.x[:n]
            cand_y = res.x[n:2*n]
            cand_r = res.x[2*n:]
            
            valid = True
            for i in range(n):
                if cand_r[i] <= 1e-12 or cand_x[i] < cand_r[i] or cand_x[i] > 1 - cand_r[i] or \
                   cand_y[i] < cand_r[i] or cand_y[i] > 1 - cand_r[i]:
                    valid = False
                    break
                for j in range(i + 1, n):
                    dist = np.hypot(cand_x[i] - cand_x[j], cand_y[i] - cand_y[j])
                    if dist < cand_r[i] + cand_r[j] - 1e-8:
                        valid = False
                        break
                if not valid:
                    break

            if valid:
                score = np.sum(cand_r)
                if score > best_score:
                    best_score = score
                    best_centers = np.column_stack([cand_x, cand_y])
                    best_radii = cand_r
        except Exception:
            continue

    # Repeated optimization runs with perturbations using remaining time
    while time.perf_counter() - start_time < time_budget * 0.88:
        np.random.seed()
        pert_centers = best_centers + np.random.normal(0, 0.008, best_centers.shape)
        pert_centers = np.clip(pert_centers, 0.08, 0.92)
        pert_radii = best_radii * np.random.uniform(0.97, 1.03, n)
        x0 = np.concatenate([pert_centers[:, 0], pert_centers[:, 1], pert_radii])
        
        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints,
                           options={'maxiter': 150, 'ftol': 1e-8})
            cand_x = res.x[:n]
            cand_y = res.x[n:2*n]
            cand_r = res.x[2*n:]
            
            valid = True
            for i in range(n):
                if cand_r[i] <= 1e-12 or cand_x[i] < cand_r[i] or cand_x[i] > 1 - cand_r[i] or \
                   cand_y[i] < cand_r[i] or cand_y[i] > 1 - cand_r[i]:
                    valid = False
                    break
                for j in range(i + 1, n):
                    dist = np.hypot(cand_x[i] - cand_x[j], cand_y[i] - cand_y[j])
                    if dist < cand_r[i] + cand_r[j] - 1e-8:
                        valid = False
                        break
                if not valid:
                    break

            if valid:
                score = np.sum(cand_r)
                if score > best_score:
                    best_score = score
                    best_centers = np.column_stack([cand_x, cand_y])
                    best_radii = cand_r
        except Exception:
            break

    # Final guarantee for 1e-9 tolerance against floating-point inaccuracies
    for i in range(n):
        best_radii[i] = min(best_radii[i], best_centers[i, 0], 1.0 - best_centers[i, 0],
                            best_centers[i, 1], 1.0 - best_centers[i, 1]) * (1.0 - 1e-8)
    
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.hypot(best_centers[i, 0] - best_centers[j, 0], best_centers[i, 1] - best_centers[j, 1])
            if dist < best_radii[i] + best_radii[j]:
                factor = dist / (best_radii[i] + best_radii[j]) * (1.0 - 1e-7)
                best_radii[i] *= factor
                best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
