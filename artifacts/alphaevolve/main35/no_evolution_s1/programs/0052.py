"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize


def _pack_objective(v):
    # v: flat array of [x_0, y_0, r_0, ..., x_{n-1}, y_{n-1}, r_{n-1}]
    # We want to maximize sum of radii, so minimize negative sum
    n = len(v) // 3
    return -np.sum(v[2::3])


def _pack_objective_grad(v):
    n = len(v) // 3
    grad = np.zeros_like(v)
    grad[2::3] = -1.0
    return grad


def _make_constraints(n):
    # Containment: x_i - r_i >= 0, x_i + r_i <= 1, y_i - r_i >= 0, y_i + r_i <= 1
    # Non-overlap: dist(c_i, c_j) >= r_i + r_j <=> (x_i - x_j)^2 + (y_i - y_j)^2 >= (r_i + r_j)^2
    
    constraints = []
    
    # Containment
    for i in range(n):
        idx_x = 3 * i
        idx_y = 3 * i + 1
        idx_r = 3 * i + 2
        
        # x_i - r_i >= 0
        constraints.append({
            'type': 'ineq',
            'fun': lambda v, i=i: v[3*i] - v[3*i+2],
            'jac': lambda v, i=i: np.array([1.0 if k == 3*i else (-1.0 if k == 3*i+2 else 0.0) for k in range(len(v))])
        })
        # 1 - x_i - r_i >= 0
        constraints.append({
            'type': 'ineq',
            'fun': lambda v, i=i: 1.0 - v[3*i] - v[3*i+2],
            'jac': lambda v, i=i: np.array([-1.0 if k == 3*i else (-1.0 if k == 3*i+2 else 0.0) for k in range(len(v))])
        })
        # y_i - r_i >= 0
        constraints.append({
            'type': 'ineq',
            'fun': lambda v, i=i: v[3*i+1] - v[3*i+2],
            'jac': lambda v, i=i: np.array([1.0 if k == 3*i+1 else (-1.0 if k == 3*i+2 else 0.0) for k in range(len(v))])
        })
        # 1 - y_i - r_i >= 0
        constraints.append({
            'type': 'ineq',
            'fun': lambda v, i=i: 1.0 - v[3*i+1] - v[3*i+2],
            'jac': lambda v, i=i: np.array([-1.0 if k == 3*i+1 else (-1.0 if k == 3*i+2 else 0.0) for k in range(len(v))])
        })
        # r_i > 0
        constraints.append({
            'type': 'ineq',
            'fun': lambda v, i=i: v[3*i+2] - 1e-4,
            'jac': lambda v, i=i: np.array([1.0 if k == 3*i+2 else 0.0 for k in range(len(v))])
        })

    # Non-overlap
    for i in range(n):
        for j in range(i + 1, n):
            def overlap_fun(v, i=i, j=j):
                dx = v[3*i] - v[3*j]
                dy = v[3*i+1] - v[3*j+1]
                dist = np.sqrt(dx*dx + dy*dy + 1e-16)
                return dist - (v[3*i+2] + v[3*j+2])
            
            def overlap_jac(v, i=i, j=j):
                jac = np.zeros_like(v)
                dx = v[3*i] - v[3*j]
                dy = v[3*i+1] - v[3*j+1]
                dist = np.sqrt(dx*dx + dy*dy + 1e-16)
                if dist > 1e-12:
                    ddx = dx / dist
                    ddy = dy / dist
                else:
                    ddx, ddy = 1.0, 0.0
                jac[3*i] = ddx
                jac[3*i+1] = ddy
                jac[3*i+2] = -1.0
                jac[3*j] = -ddx
                jac[3*j+1] = -ddy
                jac[3*j+2] = -1.0
                return jac

            constraints.append({
                'type': 'ineq',
                'fun': overlap_fun,
                'jac': overlap_jac
            })
            
    return constraints


def _generate_candidate_layouts(n):
    layouts = []
    
    # 1. Grid layout
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = []
    for i in range(k):
        for j in range(k):
            if len(centers) < n:
                centers.append([(i + 0.5) / k, (j + 0.5) / k])
    centers = np.array(centers[:n])
    radii = np.full(n, 0.4 / k)
    layouts.append(np.column_stack([centers, radii]).flatten())

    # 2. Hexagonal-ish layout
    centers = []
    row = 0
    while len(centers) < n:
        y = (row + 0.5) * (np.sqrt(3) / 2) * (1.0 / (np.ceil(np.sqrt(n))))
        cols = int(np.ceil(np.sqrt(n)))
        for col in range(cols):
            x = (col + (0.5 if row % 2 == 1 else 0.0)) * (1.0 / cols)
            if len(centers) < n and 0.05 <= x <= 0.95 and 0.05 <= y <= 0.95:
                centers.append([x, y])
        row += 1
    if len(centers) < n:
        # fill remaining randomly or on grid
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
    centers = np.array(centers[:n])
    radii = np.full(n, 0.08)
    layouts.append(np.column_stack([centers, radii]).flatten())

    # 3. Random diverse layout with larger radii variation
    for _ in range(3):
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii = np.random.uniform(0.03, 0.09, size=(n,))
        layouts.append(np.column_stack([centers, radii]).flatten())

    return layouts


def _make_valid_and_score(v, n):
    v = v.copy()
    # Ensure bounds and non-overlap by iteratively shrinking/moving
    for _ in range(50):
        changed = False
        for i in range(n):
            x, y, r = v[3*i], v[3*i+1], v[3*i+2]
            r = max(r, 1e-5)
            x = np.clip(x, r, 1.0 - r)
            y = np.clip(y, r, 1.0 - r)
            v[3*i], v[3*i+1], v[3*i+2] = x, y, r
            
        for i in range(n):
            for j in range(i + 1, n):
                xi, yi, ri = v[3*i], v[3*i+1], v[3*i+2]
                xj, yj, rj = v[3*j], v[3*j+1], v[3*j+2]
                dist = np.hypot(xi - xj, yi - yj)
                min_dist = ri + rj
                if dist < min_dist:
                    if dist < 1e-12:
                        # push apart randomly
                        v[3*i] += 1e-4
                        v[3*j] -= 1e-4
                    else:
                        overlap = min_dist - dist
                        # shrink both proportionally
                        factor = dist / min_dist
                        v[3*i+2] *= max(0.9, factor * 0.95)
                        v[3*j+2] *= max(0.9, factor * 0.95)
                        changed = True
        if not changed:
            break
            
    # Final exact constraint enforcement
    for i in range(n):
        xi, yi, ri = v[3*i], v[3*i+1], v[3*i+2]
        ri = min(ri, xi, 1.0 - xi, yi, 1.0 - yi)
        v[3*i+2] = max(ri, 1e-6)
        
    for i in range(n):
        for j in range(i + 1, n):
            xi, yi, ri = v[3*i], v[3*i+1], v[3*i+2]
            xj, yj, rj = v[3*j], v[3*j+1], v[3*j+2]
            dist = np.hypot(xi - xj, yi - yj)
            if dist < ri + rj:
                if dist > 1e-12:
                    excess = (ri + rj) - dist
                    v[3*i+2] -= excess * 0.51
                    v[3*j+2] -= excess * 0.51
                    v[3*i+2] = max(v[3*i+2], 1e-6)
                    v[3*j+2] = max(v[3*j+2], 1e-6)

    centers = v.reshape(n, 3)[:, :2]
    radii = v.reshape(n, 3)[:, 2]
    return centers, radii


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers = None
    best_radii = None
    best_score = -1.0
    
    # Fallback initial valid packing
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.4 / k
    fallback_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r_init)
    
    best_centers = fallback_centers
    best_radii = fallback_radii
    best_score = np.sum(best_radii)

    constraints = _make_constraints(n)
    layouts = _generate_candidate_layouts(n)
    
    # Also add perturbed versions of fallback
    for _ in range(2):
        noisy_c = fallback_centers + np.random.uniform(-0.02, 0.02, size=fallback_centers.shape)
        noisy_r = fallback_radii * np.random.uniform(0.8, 1.2, size=fallback_radii.shape)
        layouts.append(np.column_stack([noisy_c, noisy_r]).flatten())

    for init_v in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        # Make init_v feasible first
        init_v, _ = _make_valid_and_score(init_v, n)
        init_flat = np.column_stack([init_v, np.full(n, 0.05)]).flatten() if init_v.shape[1] == 2 else init_v
        
        try:
            res = scipy.optimize.minimize(
                _pack_objective,
                init_flat,
                method='SLSQP',
                jac=_pack_objective_grad,
                constraints=constraints,
                options={'maxiter': 100, 'ftol': 1e-5}
            )
            if res.success or res.fun < 0:
                c, r = _make_valid_and_score(res.x, n)
                score = np.sum(r)
                if score > best_score:
                    best_score = score
                    best_centers = c
                    best_radii = r
        except Exception:
            pass

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
