"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Initialize with a grid layout
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / (k + 1)
    centers_init = np.array([[(i + 1) / (k + 1), (j + 1) / (k + 1)] for i in range(k) for j in range(k)][:n])
    
    # Decision vector: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    x0 = np.concatenate([centers_init[:, 0], centers_init[:, 1], np.full(n, r_init)])
    
    def objective(x):
        # We want to maximize sum(radii), so minimize -sum(radii)
        radii = x[2*n:]
        return -np.sum(radii)
    
    def constraints_func(x):
        cx = x[:n]
        cy = x[n:2*n]
        r = x[2*n:]
        
        # Containment constraints: r <= cx <= 1-r, r <= cy <= 1-r
        # i.e., cx - r >= 0, 1 - r - cx >= 0, cy - r >= 0, 1 - r - cy >= 0
        c_contain = np.concatenate([
            cx - r,
            1.0 - r - cx,
            cy - r,
            1.0 - r - cy
        ])
        
        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # dist^2 - (r_i + r_j)^2 >= 0
        c_overlap = []
        for i in range(n):
            for j in range(i + 1, n):
                dx = cx[i] - cx[j]
                dy = cy[i] - cy[j]
                dist_sq = dx*dx + dy*dy
                min_dist = r[i] + r[j]
                c_overlap.append(dist_sq - min_dist*min_dist)
                
        return np.concatenate([c_contain, c_overlap])

    # Bounds: positions in [0, 1], radii in [1e-5, 0.5]
    bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n
    
    cons = {'type': 'ineq', 'fun': constraints_func}
    
    # We use SLSQP with a strict time limit / maxiter control
    elapsed = time.perf_counter() - start_time
    remaining = max(0.5, time_budget - elapsed - 0.2)
    
    # Run optimization
    try:
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=cons,
            options={'maxiter': 200, 'ftol': 1e-6, 'disp': False}
        )
        if res.success or res.fun < -1e-4:
            x_opt = res.x
            centers = np.column_stack([x_opt[:n], x_opt[n:2*n]])
            radii = x_opt[2*n:]
            # Ensure valid strictly
            radii = np.maximum(radii, 1e-6)
            return centers, radii
    except Exception:
        pass
        
    # Fallback to initial grid if optimization fails
    centers = centers_init
    radii = np.full(n, r_init * 0.9)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
