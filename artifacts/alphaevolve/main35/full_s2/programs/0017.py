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
    # Clip to boundary
    r = np.clip(r, 1e-5, 0.5)
    c[:, 0] = np.clip(c[:, 0], r, 1.0 - r)
    c[:, 1] = np.clip(c[:, 1], r, 1.0 - r)
    
    # Scale down radii if overlapping
    for _ in range(40):
        updated = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = c[i, 0] - c[j, 0]
                dy = c[i, 1] - c[j, 1]
                d = np.sqrt(dx*dx + dy*dy)
                s = r[i] + r[j]
                if d < s:
                    if d > 1e-12:
                        factor = (d / s) * 0.99995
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

def _optimize_layout(init_c, init_r, n, maxiter=200, ftol=1e-10):
    x0 = np.hstack([init_c.flatten(), init_r])
    
    def obj(x):
        return -np.sum(x[2*n:])
        
    def jac(x):
        g = np.zeros_like(x)
        g[2*n:] = -1.0
        return g

    cons = []
    # Boundary constraints
    for i in range(n):
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([1.0 if k == 2*idx else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([-1.0 if k == 2*idx else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx+1] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([1.0 if k == 2*idx+1 else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})
        cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx+1] - x[2*n + idx],
                     'jac': lambda x, idx=i: np.array([-1.0 if k == 2*idx+1 else (-1.0 if k == 2*n+idx else 0.0) for k in range(3*n)])})

    # Non-overlap constraints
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

    bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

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
    
    # 1. Asymmetric multi-scale grid with tailored corner/edge size variations
    k = int(np.ceil(np.sqrt(n)))
    centers_grid = np.array([[(2 * i + 1) / (2 * k), (2 * j + 1) / (2 * k)] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, 0.42 / k)
    for i in range(n):
        cx, cy = centers_grid[i]
        # Larger circles near corners and edges, variable sizing in interior
        dist_edge = min(cx, 1 - cx, cy, 1 - cy)
        if dist_edge < 0.2:
            radii_grid[i] *= 1.45
        elif (i % 5) == 0:
            radii_grid[i] *= 1.25
        elif (i % 5) == 1:
            radii_grid[i] *= 0.85
        else:
            radii_grid[i] *= 1.05
    centers_grid, radii_grid = _repair(centers_grid, radii_grid, n)
    candidates.append((centers_grid, radii_grid))
    
    # 2. Dense hexagonal packing variant
    centers_hex = []
    rows = int(np.ceil(np.sqrt(n * 0.95)))
    for r_idx in range(rows):
        cols = int(np.ceil(n / rows)) + 1
        for c_idx in range(cols):
            if len(centers_hex) >= n:
                break
            y = (r_idx + 0.5) / rows
            x = (c_idx + 0.5 + (0.5 if r_idx % 2 == 1 else 0.0)) / (cols + 0.5)
            centers_hex.append([x, y])
    centers_hex = np.array(centers_hex[:n])
    radii_hex = np.full(n, 0.44 / rows)
    for i in range(n):
        cx, cy = centers_hex[i]
        if cx < 0.15 or cx > 0.85 or cy < 0.15 or cy > 0.85:
            radii_hex[i] *= 1.3
        else:
            radii_hex[i] *= (0.9 + 0.25 * (i % 3))
    centers_hex, radii_hex = _repair(centers_hex, radii_hex, n)
    candidates.append((centers_hex, radii_hex))

    # 3. Concentric spiral distribution
    centers_spiral = []
    radii_spiral = []
    for i in range(n):
        angle = 2.39996 * i  # Golden angle approximation
        rad = 0.03 + 0.43 * (i / max(1, n - 1)) ** 0.65
        x = 0.5 + rad * np.cos(angle)
        y = 0.5 + rad * np.sin(angle)
        centers_spiral.append([x, y])
        radii_spiral.append(0.04 + 0.08 * (1.0 - i / n))
    centers_spiral = np.array(centers_spiral)
    radii_spiral = np.array(radii_spiral)
    centers_spiral, radii_spiral = _repair(centers_spiral, radii_spiral, n)
    candidates.append((centers_spiral, radii_spiral))

    best_c = centers_grid
    best_r = radii_grid
    best_score = -1.0

    # Evaluate and optimize candidates
    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.6:
            break
        c_opt, r_opt, score = _optimize_layout(c_init, r_init, n, maxiter=140, ftol=1e-9)
        if score > best_score and _validate(c_opt, r_opt, n):
            best_score = score
            best_c = c_opt
            best_r = r_opt

    # Perturbation search loop to escape local optima and explore further
    rng = np.random.RandomState(42)
    while time.perf_counter() - start_time < time_budget * 0.88:
        perturb_c = best_c + rng.uniform(-0.025, 0.025, size=best_c.shape)
        perturb_r = best_r * rng.uniform(0.93, 1.07, size=best_r.shape)
        perturb_c, perturb_r = _repair(perturb_c, perturb_r, n)
        c_opt, r_opt, score = _optimize_layout(perturb_c, perturb_r, n, maxiter=110, ftol=1e-9)
        if score > best_score and _validate(c_opt, r_opt, n):
            best_score = score
            best_c = c_opt
            best_r = r_opt
        else:
            # Minor random walk fallback
            break

    # Final polish with high precision optimization
    if time.perf_counter() - start_time < time_budget * 0.95:
        c_opt, r_opt, score = _optimize_layout(best_c, best_r, n, maxiter=250, ftol=1e-11)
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
