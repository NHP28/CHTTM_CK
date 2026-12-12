"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial lattice-based centers and uniform radii
    k = int(np.ceil(np.sqrt(n)))
    centers_list = []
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
    r_init = 0.45 / (k + 0.5)
    radii = np.full(n, r_init, dtype=np.float64)
    
    x0 = np.concatenate([centers.flatten(), radii])
    
    def objective(vars_):
        rs = vars_[2*n:]
        return -np.sum(rs)
    
    def constraint_containment(vars_):
        xs = vars_[0:2*n:2]
        ys = vars_[1:2*n:2]
        rs = vars_[2*n:]
        c1 = xs - rs
        c2 = (1.0 - xs) - rs
        c3 = ys - rs
        c4 = (1.0 - ys) - rs
        c5 = rs - 1e-7
        return np.concatenate([c1, c2, c3, c4, c5])
    
    def constraint_overlap(vars_):
        xs = vars_[0:2*n:2]
        ys = vars_[1:2*n:2]
        rs = vars_[2*n:]
        
        diffs = xs[:, None] - xs[None, :]
        diffy = ys[:, None] - ys[None, :]
        dists = np.sqrt(diffs**2 + diffy**2 + 1e-16)
        
        tri_i, tri_j = np.triu_indices(n, k=1)
        return dists[tri_i, tri_j] - (rs[tri_i] + rs[tri_j])

    constraints = [
        {'type': 'ineq', 'fun': constraint_containment},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]
    
    try:
        elapsed = time.perf_counter() - start_time
        remaining = time_budget - elapsed - 0.5
        if remaining > 0.1:
            max_iter = 300 if remaining > 3.0 else 50
            res = minimize(
                objective, 
                x0, 
                method='SLSQP', 
                constraints=constraints,
                options={'maxiter': max_iter, 'ftol': 1e-7}
            )
            if res.success or res.fun < objective(x0):
                x0 = res.x
    except Exception:
        pass
    
    centers_opt = np.column_stack((x0[0:2*n:2], x0[1:2*n:2]))
    radii_opt = x0[2*n:]
    
    # Safe clipping to guarantee strict validity within tolerance 1e-9
    for i in range(n):
        max_r = min(centers_opt[i, 0], 1.0 - centers_opt[i, 0],
                    centers_opt[i, 1], 1.0 - centers_opt[i, 1])
        radii_opt[i] = max(1e-8, min(radii_opt[i], max_r - 1e-8))
        
    # Final check and minor adjustment if any overlap or border violation remains due to float precision
    for _ in range(3):
        changed = False
        for i in range(n):
            max_r = min(centers_opt[i, 0], 1.0 - centers_opt[i, 0],
                        centers_opt[i, 1], 1.0 - centers_opt[i, 1])
            if radii_opt[i] > max_r:
                radii_opt[i] = max_r - 1e-9
                changed = True
        for i in range(n):
            for j in range(i + 1, n):
                d = np.hypot(centers_opt[i, 0] - centers_opt[j, 0], centers_opt[i, 1] - centers_opt[j, 1])
                s = radii_opt[i] + radii_opt[j]
                if d < s:
                    over = s - d + 1e-9
                    radii_opt[i] = max(1e-8, radii_opt[i] - over / 2)
                    radii_opt[j] = max(1e-8, radii_opt[j] - over / 2)
                    changed = True
        if not changed:
            break
            
    return centers_opt, radii_opt
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
