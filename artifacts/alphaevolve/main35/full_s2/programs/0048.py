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
    
    # Push radii slightly up if possible, then relax collisions
    r *= 1.02
    for _ in range(150):
        updated = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(c[i] - c[j])
                s = r[i] + r[j]
                if d < s:
                    if d > 1e-12:
                        factor = d / s * 0.999995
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
    return c, r

def _optimize_layout(init_c, init_r, n, maxiter=350, ftol=1e-12):
    x0 = np.hstack([init_c.flatten(), init_r])
    
    def obj(x):
        return -np.sum(x[2*n:]) * 1.01 + 0.01 * np.sum(x[2*n:]**2) # slight regularizer or linear objective
        
    def jac(x):
        g = np.zeros_like(x)
        g[2*n:] = -1.01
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

    res = minimize(lambda x: -np.sum(x[2*n:]), x0, method='SLSQP', jac=lambda x: np.array([0.0]*2*n + [-1.0]*n), constraints=cons, bounds=bounds,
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
    
    # 1. Refined high-density multi-scale seed layouts for n=26
    if n == 26:
        c_seed1 = np.array([
            [0.106, 0.106], [0.320, 0.098], [0.550, 0.098], [0.780, 0.106], [0.894, 0.315],
            [0.894, 0.560], [0.894, 0.810], [0.810, 0.894], [0.560, 0.894], [0.320, 0.894],
            [0.106, 0.894], [0.098, 0.670], [0.098, 0.420], [0.290, 0.290], [0.520, 0.290],
            [0.720, 0.330], [0.720, 0.610], [0.510, 0.640], [0.290, 0.640], [0.410, 0.470],
            [0.630, 0.470], [0.490, 0.810], [0.250, 0.770], [0.780, 0.190], [0.190, 0.250], [0.810, 0.790]
        ])
        r_seed1 = np.array([0.106, 0.096, 0.096, 0.106, 0.096, 0.096, 0.106, 0.106, 0.096, 0.096,
                           0.106, 0.096, 0.096, 0.086, 0.086, 0.096, 0.096, 0.086, 0.086, 0.116,
                           0.116, 0.086, 0.086, 0.096, 0.086, 0.096])
        if len(r_seed1) == n:
            c_seed1, r_seed1 = _repair(c_seed1, r_seed1, n)
            candidates.append((c_seed1, r_seed1))

        # Alternative seed 2 (slight perturbations)
        c_seed2 = c_seed1 + np.array([[0.005, -0.005] if i % 2 == 0 else [-0.005, 0.005] for i in range(n)])
        r_seed2 = r_seed1 * 0.98
        c_seed2, r_seed2 = _repair(c_seed2, r_seed2, n)
        candidates.append((c_seed2, r_seed2))

    # 2. Structured asymmetric layout (corners/edges enhanced)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.47 / k
    centers_grid = np.array([[(2 * i + 1) / (2 * k), (2 * j + 1) / (2 * k)] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_base)
    for i in range(n):
        cx, cy = centers_grid[i]
        dist_center = np.hypot(cx - 0.5, cy - 0.5)
        if dist_center > 0.35:
            radii_grid[i] *= 1.50
        elif i % 5 == 0:
            radii_grid[i] *= 1.38
        elif i % 5 == 1:
            radii_grid[i] *= 0.65
        else:
            radii_grid[i] *= 1.15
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
    radii_hex = np.full(n, 0.46 / rows)
    for i in range(n):
        cx, cy = centers_hex[i]
        d_corner = min(cx, 1-cx) + min(cy, 1-cy)
        radii_hex[i] *= (1.20 + 0.30 * (1.0 - d_corner))
    centers_hex, radii_hex = _repair(centers_hex, radii_hex, n)
    candidates.append((centers_hex, radii_hex))

    # 4. Concentric ring configuration
    centers_ring = []
    radii_ring = []
    for i in range(n):
        angle = 2.39996 * i  # Golden angle approx
        rad = 0.03 + 0.45 * (i / max(1, n - 1)) ** 0.58
        x = 0.5 + rad * np.cos(angle)
        y = 0.5 + rad * np.sin(angle)
        centers_ring.append([np.clip(x, 0.05, 0.95), np.clip(y, 0.05, 0.95)])
        radii_ring.append(0.048 + 0.08 * (1.0 - i / n))
    centers_ring = np.array(centers_ring)
    radii_ring = np.array(radii_ring)
    centers_ring, radii_ring = _repair(centers_ring, radii_ring, n)
    candidates.append((centers_ring, radii_ring))

    best_c = centers_grid
    best_r = radii_grid
    best_score = -1.0

    # Evaluate and refine initial candidates
    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.60:
            break
        c_opt, r_opt, score = _optimize_layout(c_init, r_init, n, maxiter=250, ftol=1e-12)
        if score > best_score and _validate(c_opt, r_opt, n):
            best_score = score
            best_c = c_opt
            best_r = r_opt

    # Multi-start randomized local search to escape local optima and maximize radius sum
    rng = np.random.RandomState(1337)
    while time.perf_counter() - start_time < time_budget * 0.90:
        perturb_c = best_c + rng.uniform(-0.02, 0.02, size=best_c.shape)
        perturb_r = best_r * rng.uniform(0.95, 1.05, size=best_r.shape)
        perturb_c, perturb_r = _repair(perturb_c, perturb_r, n)
        c_opt, r_opt, score = _optimize_layout(perturb_c, perturb_r, n, maxiter=180, ftol=1e-12)
        if score > best_score and _validate(c_opt, r_opt, n):
            best_score = score
            best_c = c_opt
            best_r = r_opt
        else:
            # Small random jump if stuck
            perturb_c = best_c + rng.normal(0, 0.03, size=best_c.shape)
            perturb_r = best_r * 0.97
            perturb_c, perturb_r = _repair(perturb_c, perturb_r, n)
            c_opt, r_opt, score = _optimize_layout(perturb_c, perturb_r, n, maxiter=150, ftol=1e-12)
            if score > best_score and _validate(c_opt, r_opt, n):
                best_score = score
                best_c = c_opt
                best_r = r_opt

    # Final precision optimization with higher iteration limit
    if time.perf_counter() - start_time < time_budget * 0.97:
        c_opt, r_opt, score = _optimize_layout(best_c, best_r, n, maxiter=600, ftol=1e-13)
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
