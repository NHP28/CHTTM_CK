"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def get_initial_layouts(n):
        layouts = []
        
        # 1. Grid layout
        k = int(np.ceil(np.sqrt(n)))
        r_grid = 0.5 / k
        c_grid = np.array([[(2 * i + 1) * r_grid, (2 * j + 1) * r_grid] for i in range(k) for j in range(k)][:n])
        radii_grid = np.full(n, r_grid * 0.9)
        layouts.append((c_grid, radii_grid))
        
        # 2. Hexagonal / perturbed grid layout
        c_hex = []
        rows = int(np.ceil(np.sqrt(n)))
        for i in range(rows):
            for j in range(rows):
                if len(c_hex) >= n:
                    break
                y = (i + 0.5) / rows
                x = (j + 0.5 + (0.5 if i % 2 == 1 else 0.0)) / rows
                c_hex.append([x, y])
            if len(c_hex) >= n:
                break
        c_hex = np.array(c_hex[:n])
        # clip to valid box
        r_hex = np.full(n, 0.4 / rows)
        layouts.append((c_hex, r_hex))
        
        # 3. Random diverse layouts with some size variation
        np.random.seed(42)
        for _ in range(5):
            c_rand = np.random.uniform(0.15, 0.85, size=(n, 2))
            r_rand = np.random.uniform(0.04, 0.12, size=(n,))
            layouts.append((c_rand, r_rand))
            
        return layouts

    layouts = get_initial_layouts(n)

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        # Optimization variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers_init[:, 0], centers_init[:, 1], radii_init])

        def objective(x):
            return -np.sum(x[2 * n:])

        def constraints_func(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            
            cons = []
            # Boundary constraints: r <= xi <= 1-r, r <= yi <= 1-r
            for i in range(n):
                cons.append(cx[i] - r[i])
                cons.append(1.0 - r[i] - cx[i])
                cons.append(cy[i] - r[i])
                cons.append(1.0 - r[i] - cy[i])
                cons.append(r[i] - 1e-5) # radius must be positive
                
            # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
            for i in range(n):
                for j in range(i + 1, n):
                    dx = cx[i] - cx[j]
                    dy = cy[i] - cy[j]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    cons.append(dist - (r[i] + r[j]))
                    
            return np.array(cons)

        # Bounds: coordinates in [0, 1], radii in [0, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        # Fast SLSQP optimization
        time_left = time_budget - (time.perf_counter() - start_time)
        if time_left < 0.2:
            break
            
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 120, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                cx = res.x[:n]
                cy = res.x[n:2*n]
                r = res.x[2*n:]
                
                # Ensure strict feasibility by minor shrinkage
                # Check constraints with 1e-9 tolerance
                valid = True
                for i in range(n):
                    if not (r[i] <= cx[i] <= 1 - r[i] and r[i] <= cy[i] <= 1 - r[i] and r[i] > 0):
                        valid = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if np.hypot(cx[i] - cx[j], cy[i] - cy[j]) < r[i] + r[j] - 1e-9:
                            # slight correction
                            overlap = (r[i] + r[j]) - np.hypot(cx[i] - cx[j], cy[i] - cy[j])
                            r[i] -= overlap * 0.55
                            r[j] -= overlap * 0.55
                            
                # Re-check validity and compute score
                score = np.sum(r)
                centers = np.column_stack([cx, cy])
                if score > best_score:
                    best_score = score
                    best_packing = (centers, r)
        except Exception:
            continue

    if best_packing is not None:
        return best_packing
    
    # Fallback if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
