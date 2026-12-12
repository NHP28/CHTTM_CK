"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple initial layouts
    layouts = []
    
    # Layout 1: Grid layout
    k = int(np.ceil(np.sqrt(n)))
    r_grid = 0.5 / (k + 1)
    centers_grid = np.array([[(i + 1) / (k + 1), (j + 1) / (k + 1)] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_grid * 0.9)
    layouts.append((centers_grid, radii_grid))
    
    # Layout 2: Hexagonal-ish / offset rows
    centers_hex = []
    rows = int(np.ceil(np.sqrt(n)))
    cols = int(np.ceil(n / rows))
    for i in range(rows):
        for j in range(cols):
            if len(centers_hex) >= n:
                break
            x = (j + 0.5 + (0.5 if i % 2 == 1 else 0)) / (cols + 0.5)
            y = (i + 0.5) / (rows + 1)
            x = np.clip(x, 0.1, 0.9)
            y = np.clip(y, 0.1, 0.9)
            centers_hex.append([x, y])
    centers_hex = np.array(centers_hex[:n])
    radii_hex = np.full(n, 0.3 / rows)
    layouts.append((centers_hex, radii_hex))
    
    # Layout 3: Random with larger corner/edge bias
    np.random.seed(42)
    for _ in range(3):
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.random.uniform(0.03, 0.08, n)
        layouts.append((c, r))

    best_valid_packing = None
    best_score = -1.0

    def objective(x):
        # maximize sum of radii -> minimize negative sum of radii
        return -np.sum(x[2*n:])

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # 1. Containment constraints: r_i <= c_x <= 1 - r_i, r_i <= c_y <= 1 - r_i
        # equivalent to: c_x - r_i >= 0, 1 - r_i - c_x >= 0, etc.
        consts = []
        for i in range(n):
            xi, yi = centers[i]
            ri = radii[i]
            consts.append(xi - ri)
            consts.append(1.0 - ri - xi)
            consts.append(yi - ri)
            consts.append(1.0 - ri - yi)
            consts.append(ri - 0.001) # ri > 0
            
        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                consts.append(dist - (radii[i] + radii[j]))
                
        return np.array(consts)

    # Try to optimize each layout within time budget
    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Bounds: centers in [0, 1], radii in [0.001, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n
        
        try:
            # We can use SLSQP
            time_left = time_budget - (time.perf_counter() - start_time)
            maxiter = min(150, max(20, int(time_left * 30)))
            if maxiter <= 0:
                break
                
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': maxiter, 'ftol': 1e-6}
            )
            
            if res.success or res.nit > 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                
                # Verify and strictly enforce validity by shrinking slightly if needed
                valid = True
                for i in range(n):
                    xi, yi = c_opt[i]
                    ri = r_opt[i]
                    if xi - ri < -1e-9 or xi + ri > 1.0 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1.0 + 1e-9 or ri <= 0:
                        valid = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if np.linalg.norm(c_opt[i] - c_opt[j]) < (r_opt[i] + r_opt[j]) - 1e-9:
                            valid = False
                            
                if valid:
                    # Clip / shrink to be 100% safe
                    for i in range(n):
                        r_opt[i] = min(r_opt[i], c_opt[i, 0], 1.0 - c_opt[i, 0], c_opt[i, 1], 1.0 - c_opt[i, 1])
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.linalg.norm(c_opt[i] - c_opt[j])
                            if d < r_opt[i] + r_opt[j]:
                                scale = d / (r_opt[i] + r_opt[j])
                                r_opt[i] *= scale * 0.999
                                r_opt[j] *= scale * 0.999
                                
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_valid_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_valid_packing is not None:
        return best_valid_packing

    # Fallback if optimization failed completely
    return centers_grid, radii_grid
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
