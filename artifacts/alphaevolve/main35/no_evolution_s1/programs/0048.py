"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _make_valid(centers, radii, n):
    """Ensure strict validity within tolerances by iteratively resolving overlaps and boundary violations."""
    # Clip centers to be inside
    for it in range(100):
        changed = False
        for i in range(n):
            radii[i] = max(radii[i], 1e-6)
            # Boundary
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        
        # Overlaps
        for i in range(n):
            for j in range(i + 1, n):
                diff = centers[i] - centers[j]
                dist = np.linalg.norm(diff)
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    changed = True
                    if dist < 1e-9:
                        direction = np.array([1.0, 0.0])
                    else:
                        direction = diff / dist
                    # push apart and shrink slightly
                    over = min_dist - dist + 1e-7
                    centers[i] += 0.5 * over * direction
                    centers[j] -= 0.5 * over * direction
                    radii[i] *= 0.99
                    radii[j] *= 0.99
        if not changed:
            break
    # Final strict boundary & radii check
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
        radii[i] = max(radii[i], 1e-6)
    return centers, radii

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial candidates
    candidates = []
    
    # 1. Regular grid with perturbed radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    centers_grid = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_base * 0.9)
    candidates.append((centers_grid, radii_grid))
    
    # 2. Hexagonal-like staggered rows
    centers_hex = []
    y = r_base
    row = 0
    while len(centers_hex) < n:
        x_offset = (row % 2) * r_base
        x = r_base + x_offset
        while x <= 1.0 - r_base and len(centers_hex) < n:
            centers_hex.append([x, y])
            x += 2 * r_base
        y += r_base * np.sqrt(3)
        row += 1
    if len(centers_hex) == n:
        centers_hex = np.array(centers_hex)
        radii_hex = np.full(n, r_base * 0.85)
        candidates.append((centers_hex, radii_hex))
        
    # 3. Corner/edge biased structures
    np.random.seed(42)
    for _ in range(5):
        c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rad = np.random.uniform(0.02, 0.1, size=(n,))
        c, rad = _make_valid(c, rad, n)
        candidates.append((c, rad))

    best_packing = None
    best_score = -1.0
    
    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        
        # 1. Containment: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # i.e., x_i - r_i >= 0, 1 - r_i - x_i >= 0
        for i in range(n):
            def c_xmin(x, idx=i): return x[idx] - x[2*n + idx]
            def c_xmax(x, idx=i): return 1.0 - x[idx] - x[2*n + idx]
            def c_ymin(x, idx=i): return x[n + idx] - x[2*n + idx]
            def c_ymax(x, idx=i): return 1.0 - x[n + idx] - x[2*n + idx]
            
            cons.append({'type': 'ineq', 'fun': c_xmin})
            cons.append({'type': 'ineq', 'fun': c_xmax})
            cons.append({'type': 'ineq', 'fun': c_ymin})
            cons.append({'type': 'ineq', 'fun': c_ymax})

        # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def c_overlap(x, idx1=i, idx2=j):
                    dx = x[idx1] - x[idx2]
                    dy = x[n + idx1] - x[n + idx2]
                    dist_sq = dx*dx + dy*dy
                    min_r = x[2*n + idx1] + x[2*n + idx2]
                    return dist_sq - min_r*min_r
                cons.append({'type': 'ineq', 'fun': c_overlap})

        # Bounds for variables
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n
        
        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=cons, bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = _make_valid(c_opt, r_opt, n)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is None:
        # Fallback to simple grid
        centers = centers_grid
        radii = np.full(n, 0.4 / k)
        best_packing = _make_valid(centers, radii, n)

    # Final validity assurance
    c, r = best_packing
    return _make_valid(c, r, n)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
