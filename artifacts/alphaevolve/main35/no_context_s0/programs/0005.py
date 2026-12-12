"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial lattice-based centers and uniform radii
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / (k + 0.5)
    
    centers_list = []
    # Try a slight staggered hexagonal/grid layout
    for i in range(k):
        for j in range(k):
            x = (i + 0.5) / k
            y = (j + 0.5) / k
            centers_list.append([x, y])
            if len(centers_list) == n:
                break
        if len(centers_list) == n:
            break
    centers = np.array(centers_list, dtype=np.float64)
    radii = np.full(n, 0.5 / (k + 1.0), dtype=np.float64)
    
    # We will optimize variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
    x0 = np.concatenate([centers.flatten(), radii])
    
    # Objective: maximize sum of radii -> minimize negative sum of radii
    def objective(vars_):
        rs = vars_[2*n:]
        return -np.sum(rs)
    
    # Constraints list for scipy.optimize.minimize
    # 1. Containment: r_i <= x_i <= 1 - r_i and r_i <= y_i <= 1 - r_i
    # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j for all i < j
    
    def constraint_containment(vars_):
        xs = vars_[0:2*n:2]
        ys = vars_[1:2*n:2]
        rs = vars_[2*n:]
        # xs - rs >= 0, 1 - xs - rs >= 0, ys - rs >= 0, 1 - ys - rs >= 0
        c1 = xs - rs
        c2 = (1.0 - xs) - rs
        c3 = ys - rs
        c4 = (1.0 - ys) - rs
        c5 = rs - 1e-6  # radius must be positive
        return np.concatenate([c1, c2, c3, c4, c5])
    
    def constraint_overlap(vars_):
        xs = vars_[0:2*n:2]
        ys = vars_[1:2*n:2]
        rs = vars_[2*n:]
        
        diffs = xs[:, None] - xs[None, :]
        diffy = ys[:, None] - ys[None, :]
        dists = np.sqrt(diffs**2 + diffy**2 + 1e-16)
        
        # We only care about upper triangle i < j
        tri_i, tri_j = np.triu_indices(n, k=1)
        # dists >= rs_i + rs_j -> dists - rs_i - rs_j >= 0
        return dists[tri_i, tri_j] - (rs[tri_i] + rs[tri_j])

    constraints = [
        {'type': 'ineq', 'fun': constraint_containment},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]
    
    # Run SLSQP optimization with a time limit check or restricted iterations
    # Since scipy doesn't support direct time limits, we use maxiter
    try:
        elapsed = time.perf_counter() - start_time
        remaining = time_budget - elapsed - 0.5
        if remaining > 0.1:
            max_iter = 200 if remaining > 3.0 else 50
            res = minimize(
                objective, 
                x0, 
                method='SLSQP', 
                constraints=constraints,
                options={'maxiter': max_iter, 'ftol': 1e-6}
            )
            if res.success or res.fun < objective(x0):
                x0 = res.x
    except Exception:
        pass
    
    centers_opt = np.column_stack((x0[0:2*n:2], x0[1:2*n:2]))
    radii_opt = np.maximum(x0[2*n:], 1e-6)
    
    # Final safety check to guarantee validity within tolerance 1e-9
    # Clip radii and centers slightly if needed to avoid floating point violations
    for i in range(n):
        radii_opt[i] = min(radii_opt[i], centers_opt[i, 0], 1 - centers_opt[i, 0],
                           centers_opt[i, 1], 1 - centers_opt[i, 1])
    
    return centers_opt, radii_opt
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
