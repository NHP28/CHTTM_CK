"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _validate(centers, radii, n):
    centers = np.asarray(centers)
    radii = np.asarray(radii)
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
        return False
    if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
            if dist < radii[i] + radii[j] - 1e-9:
                return False
    return True

def _repair(centers, radii, n):
    centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
    # Iterative tightening/loosening to guarantee validity
    for _ in range(20):
        # Check overlaps
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                min_d = radii[i] + radii[j]
                if d < min_d:
                    if d > 1e-12:
                        overlap = min_d - d
                        # Push apart proportional to inverse radii or equal
                        shift = overlap / 2.0
                        nx, ny = (centers[j] - centers[i]) / d
                        centers[i] -= nx * shift
                        centers[j] += nx * shift
                        centers[i] -= ny * shift
                        centers[j] += ny * shift
                    changed = True
        # Check boundaries
        centers[:, 0] = np.clip(centers[:, 0], radii, 1 - radii)
        centers[:, 1] = np.clip(centers[:, 1], radii, 1 - radii)
        if not changed:
            break
    
    # Scale down radii if any overlap remains
    scale = 1.0
    for _ in range(50):
        if _validate(centers, radii * scale, n):
            break
        scale *= 0.99
    radii = radii * scale
    return centers, radii

def _get_initial_layouts(n):
    layouts = []
    
    # 1. Grid layout with varying radii
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    rad = np.full(n, r * 0.9)
    # Make some larger and some smaller
    for i in range(n):
        if i % 3 == 0:
            rad[i] *= 1.2
        elif i % 3 == 1:
            rad[i] *= 0.8
    layouts.append((c, rad))

    # 2. Hexagonal-ish layout
    c_list = []
    r_list = []
    y = 0.1
    row = 0
    while len(c_list) < n:
        x_offset = 0.05 if row % 2 == 1 else 0.1
        x = x_offset
        while x < 0.95 and len(c_list) < n:
            c_list.append([x, y])
            r_list.append(0.04)
            x += 0.12
        y += 0.1
        row += 1
    if len(c_list) >= n:
        layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))

    # 3. Random diverse layout with larger boundary circles
    np.random.seed(42)
    c = np.random.uniform(0.15, 0.85, (n, 2))
    rad = np.random.uniform(0.03, 0.08, n)
    # Put corners large
    if n >= 4:
        c[0] = [0.1, 0.1]; rad[0] = 0.09
        c[1] = [0.9, 0.1]; rad[1] = 0.09
        c[2] = [0.1, 0.9]; rad[2] = 0.09
        c[3] = [0.9, 0.9]; rad[3] = 0.09
    layouts.append((c, rad))

    return layouts

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    layouts = _get_initial_layouts(n)
    best_centers, best_radii = layouts[0]
    best_centers, best_radii = _repair(best_centers, best_radii, n)
    best_score = np.sum(best_radii)

    # Optimization setup
    # x vector: [c_0_x, c_0_y, r_0, c_1_x, c_1_y, r_1, ...]
    
    def objective(x):
        # We want to maximize sum of radii, so minimize negative sum
        return -np.sum(x[2::3])

    def objective_jac(x):
        jac = np.zeros_like(x)
        jac[2::3] = -1.0
        return jac

    # Constraints list
    # 1. Box constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
    # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
    
    # We can use scipy's Bounds and NonlinearConstraint for efficiency and robustness
    
    bounds = []
    for i in range(n):
        bounds.extend([(0.001, 0.999), (0.001, 0.999), (0.001, 0.5)])
    bounds = scipy.optimize.Bounds(
        lb=[b[0] for b in bounds],
        ub=[b[1] for b in bounds]
    )

    def constraint_box(x):
        res = []
        for i in range(n):
            cx, cy, r = x[3*i], x[3*i+1], x[3*i+2]
            res.extend([
                cx - r,              # cx - r >= 0
                (1 - cx) - r,        # 1 - cx - r >= 0
                cy - r,              # cy - r >= 0
                (1 - cy) - r         # 1 - cy - r >= 0
            ])
        return np.array(res)

    def constraint_overlap(x):
        res = []
        for i in range(n):
            ci = x[3*i : 3*i+2]
            ri = x[3*i+2]
            for j in range(i + 1, n):
                cj = x[3*j : 3*j+2]
                rj = x[3*j+2]
                d = np.linalg.norm(ci - cj)
                res.append(d - (ri + rj))
        return np.array(res)

    # Build constraint objects for SLSQP
    constraints = [
        {'type': 'ineq', 'fun': constraint_box},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]

    for idx, (c_init, r_init) in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        x0 = np.empty(3 * n)
        for i in range(n):
            x0[3*i] = c_init[i, 0]
            x0[3*i+1] = c_init[i, 1]
            x0[3*i+2] = r_init[i]

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_jac,
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 200, 'ftol': 1e-4}
            )
            if res.success or res.nit > 0:
                x_opt = res.x
                c_opt = x_opt[0::3].copy()
                c_opt = np.column_stack([x_opt[0::3], x_opt[1::3]])
                r_opt = x_opt[2::3].copy()
                
                c_opt, r_opt = _repair(c_opt, r_opt, n)
                score = np.sum(r_opt)
                if score > best_score and _validate(c_opt, r_opt, n):
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    # Additional perturbation attempts if time permits
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85 and attempts < 5:
        attempts += 1
        np.random.seed(attempts * 13)
        # Perturb best found so far
        c_pert = best_centers + np.random.normal(0, 0.01, best_centers.shape)
        r_pert = best_radii * np.random.uniform(0.9, 1.1, best_radii.shape)
        c_pert, r_pert = _repair(c_pert, r_pert, n)
        
        x0 = np.empty(3 * n)
        for i in range(n):
            x0[3*i] = c_pert[i, 0]
            x0[3*i+1] = c_pert[i, 1]
            x0[3*i+2] = r_pert[i]

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_jac,
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-4}
            )
            if res.success or res.nit > 0:
                x_opt = res.x
                c_opt = np.column_stack([x_opt[0::3], x_opt[1::3]])
                r_opt = x_opt[2::3].copy()
                c_opt, r_opt = _repair(c_opt, r_opt, n)
                score = np.sum(r_opt)
                if score > best_score and _validate(c_opt, r_opt, n):
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    # Final safety check and repair
    best_centers, best_radii = _repair(best_centers, best_radii, n)
    if not _validate(best_centers, best_radii, n):
        # Fallback to safe grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = _repair(best_centers, best_radii, n)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
