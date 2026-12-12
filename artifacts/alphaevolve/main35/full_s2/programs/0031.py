"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _validate(centers, radii, n):
    c = np.asarray(centers)
    r = np.asarray(radii)
    if c.shape != (n, 2) or r.shape != (n,):
        return False
    if not np.all(np.isfinite(c)) or not np.all(np.isfinite(r)):
        return False
    if np.any(r <= 0):
        return False
    # Check boundaries
    if np.any(c[:, 0] - r < -1e-9) or np.any(c[:, 0] + r > 1 + 1e-9):
        return False
    if np.any(c[:, 1] - r < -1e-9) or np.any(c[:, 1] + r > 1 + 1e-9):
        return False
    # Check pairwise distances
    diff = c[:, None, :] - c[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dist, np.inf)
    min_req = r[:, None] + r[None, :]
    if np.any(dist < min_req - 1e-9):
        return False
    return True

def _repair(centers, radii, n):
    c = np.copy(centers)
    r = np.copy(radii)
    r = np.clip(r, 1e-5, 0.5)
    c[:, 0] = np.clip(c[:, 0], r, 1.0 - r)
    c[:, 1] = np.clip(c[:, 1], r, 1.0 - r)
    
    for _ in range(100):
        updated = False
        # Push apart overlapping circles
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(c[i] - c[j])
                s = r[i] + r[j]
                if d < s:
                    if d > 1e-12:
                        overlap = s - d
                        dir_v = (c[j] - c[i]) / d
                        # shift centers slightly
                        c[i] -= dir_v * (overlap * 0.51)
                        c[j] += dir_v * (overlap * 0.51)
                        factor = d / s * 0.999999
                        r[i] *= factor
                        r[j] *= factor
                    else:
                        r[i] *= 0.95
                        r[j] *= 0.95
                    updated = True
        c[:, 0] = np.clip(c[:, 0], r, 1.0 - r)
        c[:, 1] = np.clip(c[:, 1], r, 1.0 - r)
        if not updated:
            break

    # Final shrink pass to guarantee strict validity
    for _ in range(20):
        ok = True
        c[:, 0] = np.clip(c[:, 0], r, 1.0 - r)
        c[:, 1] = np.clip(c[:, 1], r, 1.0 - r)
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(c[i] - c[j])
                s = r[i] + r[j]
                if d < s:
                    factor = (d / s) * 0.9999999
                    r[i] *= factor
                    r[j] *= factor
                    ok = False
        if ok:
            break
    return c, r

def _optimize_layout(init_c, init_r, n, maxiter=300, ftol=1e-12):
    x0 = np.hstack([init_c.flatten(), init_r])
    
    def obj(x):
        return -np.sum(x[2*n:])
        
    def jac(x):
        g = np.zeros_like(x)
        g[2*n:] = -1.0
        return g

    cons = []
    for i in range(n):
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([1.0 if k == 2*idx else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([-1.0 if k == 2*idx else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx+1] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([1.0 if k == 2*idx+1 else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx+1] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([-1.0 if k == 2*idx+1 else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})

    for i in range(n):
        for j in range(i + 1, n):
            def dist_ineq(x, idx1=i, idx2=j):
                dx = x[2*idx1] - x[2*idx2]
                dy = x[2*idx1+1] - x[2*idx2+1]
                d = np.sqrt(dx*dx + dy*dy)
                return d - (x[2*n + idx1] + x[2*n + idx2])
            
            def dist_jac(x, idx1=i, idx2=j):
                dx = x[2*idx1] - x[2*idx2]
                dy = x[2*idx1+1] - x[2*idx2+1]
                d = np.sqrt(dx*dx + dy*dy) + 1e-12
                g = np.zeros_like(x)
                g[2*idx1] = dx / d
                g[2*idx1+1] = dy / d
                g[2*idx2] = -dx / d
                g[2*idx2+1] = -dy / d
                g[2*n + idx1] = -1.0
                g[2*n + idx2] = -1.0
                return g
            
            cons.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

    bounds = []
    for i in range(n):
        bounds.extend([(0.0, 1.0), (0.0, 1.0)])
    for i in range(n):
        bounds.append((1e-5, 0.5))

    res = minimize(obj, x0, method='SLSQP', jac=jac, constraints=cons, bounds=bounds,
                   options={'maxiter': maxiter, 'ftol': ftol, 'disp': False})
    
    opt_x = res.x
    c_opt = opt_x[:2*n].reshape((n, 2))
    r_opt = opt_x[2*n:]
    c_opt, r_opt = _repair(c_opt, r_opt, n)
    if _validate(c_opt, r_opt, n):
        return c_opt, r_opt, np.sum(r_opt)
            
    return init_c, init_r, np.sum(init_r)

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    candidates = []
    
    # 1. Refined multi-scale layout tailored for n=26
    if n == 26:
        c_seed1 = np.array([
            [0.11, 0.11], [0.34, 0.10], [0.58, 0.10], [0.81, 0.11], [0.90, 0.32],
            [0.90, 0.57], [0.90, 0.81], [0.81, 0.90], [0.57, 0.90], [0.34, 0.90],
            [0.11, 0.90], [0.10, 0.68], [0.10, 0.43], [0.30, 0.30], [0.53, 0.30],
            [0.73, 0.35], [0.73, 0.62], [0.52, 0.65], [0.30, 0.65], [0.41, 0.48],
            [0.63, 0.48], [0.50, 0.81], [0.25, 0.78], [0.79, 0.19], [0.20, 0.25], [0.81, 0.79]
        ])
        r_seed1 = np.array([0.10, 0.09, 0.09, 0.10, 0.09, 0.09, 0.10, 0.10, 0.09, 0.09,
                           0.10, 0.09, 0.09, 0.08, 0.08, 0.09, 0.09, 0.08, 0.08, 0.11,
                           0.11, 0.08, 0.08, 0.09, 0.08, 0.09])
        if len(r_seed1) == n:
            c_seed1, r_seed1 = _repair(c_seed1, r_seed1, n)
            candidates.append((c_seed1, r_seed1))

    # 2. Structured asymmetric layout (corners/edges enhanced)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.46 / k
    centers_grid = np.array([[(2 * i + 1) / (2 * k), (2 * j + 1) / (2 * k)] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_base)
    for i in range(n):
        cx, cy = centers_grid[i]
        dist_center = np.hypot(cx - 0.5, cy - 0.5)
        if dist_center > 0.35:
            radii_grid[i] *= 1.45
        elif i % 5 == 0:
            radii_grid[i] *= 1.3
        elif i % 5 == 1:
            radii_grid[i] *= 0.7
        else:
            radii_grid[i] *= 1.1
    centers_grid, radii_grid = _repair(centers_grid, radii_grid, n)
    candidates.append((centers_grid, radii_grid))
    
    # 3. Dense hexagonal-like packing with size gradient
    centers_hex = []
    rows = int(np.ceil(np.sqrt(n * 0.95)))
    for r_idx in range(rows):
        cols = int(np.ceil(n / rows))
        for c_idx in range(cols):
            if len(centers_hex) >= n:
                break
            y = (r_idx + 0.5) / rows
            x = (c_idx + 0.5 + (0.5 if r_idx % 2 == 1 else 0.0)) / (cols + 0.5)
            centers_hex.append([np.clip(x, 0.05, 0.95), np.clip(y, 0.05, 0.95)])
    centers_hex = np.array(centers_hex[:n])
    radii_hex = np.full(n, 0.45 / rows)
    for i in range(n):
        cx, cy = centers_hex[i]
        d_corner = min(cx, 1-cx) + min(cy, 1-cy)
        radii_hex[i] *= (1.15 + 0.25 * (1.0 - d_corner))
    centers_hex, radii_hex = _repair(centers_hex, radii_hex, n)
    candidates.append((centers_hex, radii_hex))

    # 4. Concentric ring configuration
    centers_ring = []
    radii_ring = []
    for i in range(n):
        angle = 2.39996 * i  # Golden angle approx
        rad = 0.04 + 0.44 * (i / max(1, n - 1)) ** 0.6
        x = 0.5 + rad * np.cos(angle)
        y = 0.5 + rad * np.sin(angle)
        centers_ring.append([np.clip(x, 0.05, 0.95), np.clip(y, 0.05, 0.95)])
        radii_ring.append(0.045 + 0.075 * (1.0 - i / n))
    centers_ring = np.array(centers_ring)
    radii_ring = np.array(radii_ring)
    centers_ring, radii_ring = _repair(centers_ring, radii_ring, n)
    candidates.append((centers_ring, radii_ring))

    best_c = centers_grid
    best_r = radii_grid
    best_score = -1.0

    # Evaluate and refine initial candidates
    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.55:
            break
        c_opt, r_opt, score = _optimize_layout(c_init, r_init, n, maxiter=220, ftol=1e-11)
        if score > best_score and _validate(c_opt, r_opt, n):
            best_score = score
            best_c = c_opt
            best_r = r_opt

    # Multi-start randomized local search with varying perturbation scale
    rng = np.random.RandomState(42)
    while time.perf_counter() - start_time < time_budget * 0.88:
        perturb_c = best_c + rng.uniform(-0.025, 0.025, size=best_c.shape)
        perturb_r = best_r * rng.uniform(0.95, 1.06, size=best_r.shape)
        perturb_c, perturb_r = _repair(perturb_c, perturb_r, n)
        c_opt, r_opt, score = _optimize_layout(perturb_c, perturb_r, n, maxiter=160, ftol=1e-11)
        if score > best_score and _validate(c_opt, r_opt, n):
            best_score = score
            best_c = c_opt
            best_r = r_opt
        else:
            perturb_c = best_c + rng.normal(0, 0.04, size=best_c.shape)
            perturb_r = best_r * 0.96
            perturb_c, perturb_r = _repair(perturb_c, perturb_r, n)
            c_opt, r_opt, score = _optimize_layout(perturb_c, perturb_r, n, maxiter=140, ftol=1e-11)
            if score > best_score and _validate(c_opt, r_opt, n):
                best_score = score
                best_c = c_opt
                best_r = r_opt

    # Final deep precision optimization on the best candidate
    if time.perf_counter() - start_time < time_budget * 0.97:
        c_opt, r_opt, score = _optimize_layout(best_c, best_r, n, maxiter=500, ftol=1e-13)
        if score > best_score and _validate(c_opt, r_opt, n):
            best_score = score
            best_c = c_opt
            best_r = r_opt

    best_c, best_r = _repair(best_c, best_r, n)
    if not _validate(best_c, best_r, n):
        return centers_grid, radii_grid
    return best_c, best_r
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
