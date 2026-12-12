"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Define constraints and bounds for SLSQP
    # Variables: x (n), y (n), r (n) -> total 3n variables
    
    def get_bounds(n):
        bounds = []
        # x bounds: r <= x <= 1 - r
        for _ in range(n):
            bounds.append((0.0, 1.0))
        # y bounds
        for _ in range(n):
            bounds.append((0.0, 1.0))
        # r bounds
        for _ in range(n):
            bounds.append((1e-4, 0.5))
        return bounds

    def constraints_func(v, n):
        x = v[:n]
        y = v[n:2*n]
        r = v[2*n:]
        
        cons = []
        # Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        # Equivalent to: x - r >= 0, 1 - x - r >= 0, y - r >= 0, 1 - y - r >= 0
        for i in range(n):
            cons.append(x[i] - r[i])
            cons.append(1.0 - x[i] - r[i])
            cons.append(y[i] - r[i])
            cons.append(1.0 - y[i] - r[i])
            
        # Non-overlap constraints: dist(i, j) >= r_i + r_j
        # Equivalent to: (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                dx = x[i] - x[j]
                dy = y[i] - y[j]
                dist_sq = dx*dx + dy*dy
                rad_sum = r[i] + r[j]
                cons.append(dist_sq - rad_sum*rad_sum)
                
        return np.array(cons)

    def jac_func(v, n):
        x = v[:n]
        y = v[n:2*n]
        r = v[2*n:]
        
        # Objective gradient: maximize sum(r) -> minimize -sum(r)
        # grad w.r.t x: 0, w.r.t y: 0, w.r.t r: -1
        grad_obj = np.zeros(3 * n)
        grad_obj[2*n:] = -1.0
        
        # Constraint gradients
        cons_jacs = []
        for i in range(n):
            # x[i] - r[i] >= 0
            g = np.zeros(3 * n)
            g[i] = 1.0
            g[2*n + i] = -1.0
            cons_jacs.append(g)
            
            # 1.0 - x[i] - r[i] >= 0
            g = np.zeros(3 * n)
            g[i] = -1.0
            g[2*n + i] = -1.0
            cons_jacs.append(g)
            
            # y[i] - r[i] >= 0
            g = np.zeros(3 * n)
            g[n + i] = 1.0
            g[2*n + i] = -1.0
            cons_jacs.append(g)
            
            # 1.0 - y[i] - r[i] >= 0
            g = np.zeros(3 * n)
            g[n + i] = -1.0
            g[2*n + i] = -1.0
            cons_jacs.append(g)
            
        for i in range(n):
            for j in range(i + 1, n):
                dx = x[i] - x[j]
                dy = y[i] - y[j]
                rad_sum = r[i] + r[j]
                
                g = np.zeros(3 * n)
                # w.r.t x[i]
                g[i] = 2.0 * dx
                # w.r.t x[j]
                g[j] = -2.0 * dx
                # w.r.t y[i]
                g[n + i] = 2.0 * dy
                # w.r.t y[j]
                g[n + j] = -2.0 * dy
                # w.r.t r[i]
                g[2*n + i] = -2.0 * rad_sum
                # w.r.t r[j]
                g[2*n + j] = -2.0 * rad_sum
                
                cons_jacs.append(g)
                
        return np.vstack(cons_jacs)

    def objective(v):
        return -np.sum(v[2*n:])

    def objective_jac(v):
        g = np.zeros(3 * n)
        g[2*n:] = -1.0
        return g

    # Generate initial candidates
    candidates = []
    
    # Candidate 1: Grid-based with varying sizes
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.4 / k
    xs = np.linspace(r_init, 1 - r_init, k)
    ys = np.linspace(r_init, 1 - r_init, k)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    # Add diversity in radii
    radii_init = np.full(n, r_init)
    for i in range(n):
        radii_init[i] = r_init * (0.8 + 0.4 * (i % 3) / 2)
    candidates.append((pts, radii_init))

    # Candidate 2: Hexagonal-ish layout
    pts_hex = []
    row = 0
    y_curr = 0.1
    while len(pts_hex) < n and y_curr <= 0.9:
        x_step = 0.15
        x_curr = 0.1 + (row % 2) * (x_step / 2)
        while len(pts_hex) < n and x_curr <= 0.9:
            pts_hex.append([x_curr, y_curr])
            x_curr += x_step
        y_curr += 0.14
        row += 1
    while len(pts_hex) < n:
        pts_hex.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
    pts_hex = np.array(pts_hex[:n])
    radii_hex = np.full(n, 0.06)
    candidates.append((pts_hex, radii_hex))

    # Candidate 3: Random valid-ish start
    np.random.seed(42)
    pts_rand = np.random.uniform(0.15, 0.85, (n, 2))
    radii_rand = np.full(n, 0.05)
    candidates.append((pts_rand, radii_rand))

    best_score = -1.0
    best_packing = None

    # Helper to make valid and score
    def evaluate_and_repair(x, y, r):
        # Enforce strict feasibility by shrinking radii if needed
        x = np.clip(x, r, 1.0 - r)
        y = np.clip(y, r, 1.0 - r)
        for _ in range(5):
            feasible = True
            for i in range(n):
                r[i] = min(r[i], x[i], 1.0 - x[i], y[i], 1.0 - y[i])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.hypot(x[i] - x[j], y[i] - y[j])
                    rs = r[i] + r[j]
                    if d < rs:
                        feasible = False
                        factor = d / rs * 0.999999
                        r[i] *= factor
                        r[j] *= factor
            if feasible:
                break
        return x, y, r

    for pts, rads in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        v0 = np.concatenate([pts[:, 0], pts[:, 1], rads])
        
        try:
            res = minimize(
                objective,
                v0,
                method='SLSQP',
                jac=objective_jac,
                bounds=get_bounds(n),
                constraints={'type': 'ineq', 'fun': constraints_func, 'jac': jac_func, 'args': (n,)},
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                x_opt = res.x[:n]
                y_opt = res.x[n:2*n]
                r_opt = res.x[2*n:]
                x_opt, y_opt, r_opt = evaluate_and_repair(x_opt, y_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (np.column_stack([x_opt, y_opt]), r_opt)
        except Exception:
            continue

    if best_packing is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)

    # Final safety check and repair on best packing
    centers, radii = best_packing
    x, y, r = evaluate_and_repair(centers[:, 0], centers[:, 1], radii)
    return np.column_stack([x, y]), r
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
