"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial configurations (grid and hexagonal-ish)
    best_centers = None
    best_radii = None
    best_score = -1.0
    
    # Try multiple random restarts / grid variations
    k = int(np.ceil(np.sqrt(n)))
    
    # Base grid
    xs = np.linspace(1/(2*k), 1 - 1/(2*k), k)
    ys = np.linspace(1/(2*k), 1 - 1/(2*k), k)
    xx, yy = np.meshgrid(xs, ys)
    base_centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    
    num_restarts = max(3, int(time_budget * 1.5))
    for seed in range(num_restarts):
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        rng = np.random.default_rng(seed)
        if seed == 0:
            centers = base_centers.copy()
        else:
            centers = base_centers + rng.uniform(-0.03, 0.03, base_centers.shape)
            centers = np.clip(centers, 0.05, 0.95)
            
        # Initial radii estimation using bounding box and distance to neighbors
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_bound = np.minimum(
            np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
            np.minimum(centers[:, 1], 1.0 - centers[:, 1])
        )
        radii = np.minimum(r_bound, 0.5 * np.min(dist, axis=1)) * 0.9
        radii = np.maximum(radii, 0.01)
        
        # Pack variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers[:, 0], centers[:, 1], radii])
        
        # Objective: maximize sum of radii (i.e. minimize negative sum)
        def objective(x):
            return -np.sum(x[2*n:])
            
        # Constraints
        # 1. radii > 0 and inside square: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # 2. distance >= r_i + r_j for all pairs
        def constraint_bounds(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            
            # Boundary constraints: r <= cx <= 1-r, r <= cy <= 1-r
            # -> cx - r >= 0, 1 - r - cx >= 0, cy - r >= 0, 1 - r - cy >= 0
            b1 = cx - r
            b2 = 1.0 - r - cx
            b3 = cy - r
            b4 = 1.0 - r - cy
            return np.concatenate([b1, b2, b3, b4])
            
        def constraint_overlaps(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            
            diff_x = cx[:, None] - cx[None, :]
            diff_y = cy[:, None] - cy[None, :]
            dist = np.sqrt(diff_x**2 + diff_y**2)
            
            # We want dist_ij >= r_i + r_j => dist_ij - r_i - r_j >= 0
            # Extract upper triangle indices
            iu = np.triu_indices(n, k=1)
            pair_dist = dist[iu]
            pair_r = r[iu[0]] + r[iu[1]]
            return pair_dist - pair_r
            
        # Set up bounds for variables
        # centers in [0, 1], radii in [0.001, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n
        
        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlaps}
        ]
        
        # Run SLSQP optimization with a tighter iteration limit based on time
        max_iter = 100 if time_budget > 2.0 else 40
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': max_iter, 'ftol': 1e-6})
            if res.success or res.fun < -best_score:
                opt_x = res.x
                opt_centers = np.column_stack([opt_x[:n], opt_x[n:2*n]])
                opt_radii = opt_x[2*n:]
                score = np.sum(opt_radii)
                if score > best_score:
                    best_score = score
                    best_centers = opt_centers
                    best_radii = opt_radii
        except Exception:
            pass
            
    # Fallback / refinement: ensure strict validity and maximize radii via local relaxation if optimization failed
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.99)
        
    # Final safety check & radius maximization pass
    diff = best_centers[:, None, :] - best_centers[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dist, np.inf)
    r_bound = np.minimum(
        np.minimum(best_centers[:, 0], 1.0 - best_centers[:, 0]),
        np.minimum(best_centers[:, 1], 1.0 - best_centers[:, 1])
    )
    for _ in range(20):
        r_other = np.minimum(r_bound, np.min(dist - best_radii[None, :], axis=1))
        best_radii = np.maximum(0.001, np.minimum(r_bound, r_other - 1e-8))
        
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
