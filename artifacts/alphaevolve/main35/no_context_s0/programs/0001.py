"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial layout: hex-like or grid, then perturb
    # For n=26, a grid approach with slight perturbation or optimized packing
    best_score = -1
    best_centers = None
    best_radii = None

    # Try multiple initializations
    num_restarts = 15
    for restart in range(num_restarts):
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        # Initialize random centers away from boundaries
        np.random.seed(42 + restart)
        # Start with a grid perturbed
        k = int(np.ceil(np.sqrt(n)))
        rx = 1.0 / (k + 1)
        ry = 1.0 / (k + 1)
        centers = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    x = (i + 1) * rx + np.random.uniform(-0.02, 0.02)
                    y = (j + 1) * ry + np.random.uniform(-0.02, 0.02)
                    centers.append([x, y])
        centers = np.array(centers[:n], dtype=np.float64)
        
        # Clamp to valid initial bounds
        r_init = 0.02
        centers[:, 0] = np.clip(centers[:, 0], r_init, 1.0 - r_init)
        centers[:, 1] = np.clip(centers[:, 1], r_init, 1.0 - r_init)
        
        # Optimize using scipy.optimize
        # We want to maximize sum of radii r_i subject to:
        # r_i <= x_i <= 1 - r_i
        # r_i <= y_i <= 1 - r_i
        # dist(c_i, c_j) >= r_i + r_j
        # We can optimize parameters: [x_0, y_0, r_0, x_1, y_1, r_1, ...]
        
        # Pack x, y, r into one vector
        x0 = np.zeros(3 * n)
        for i in range(n):
            x0[3*i] = centers[i, 0]
            x0[3*i+1] = centers[i, 1]
            x0[3*i+2] = 0.04 # initial radius

        def objective(vars):
            # Negative sum of radii
            radii = vars[2::3]
            return -np.sum(radii)

        # Constraints
        def constraint_func(vars):
            constraints = []
            for i in range(n):
                xi = vars[3*i]
                yi = vars[3*i+1]
                ri = vars[3*i+2]
                # x_i - r_i >= 0
                constraints.append(xi - ri)
                # 1 - x_i - r_i >= 0
                constraints.append(1.0 - xi - ri)
                # y_i - r_i >= 0
                constraints.append(yi - ri)
                # 1 - y_i - r_i >= 0
                constraints.append(1.0 - yi - ri)
                # r_i >= 1e-5
                constraints.append(ri - 1e-5)
                
            for i in range(n):
                for j in range(i + 1, n):
                    xi, yi, ri = vars[3*i], vars[3*i+1], vars[3*i+2]
                    xj, yj, rj = vars[3*j], vars[3*j+1], vars[3*j+2]
                    dist = np.sqrt((xi - xj)**2 + (yi - yj)**2)
                    constraints.append(dist - (ri + rj))
                    
            return np.array(constraints)

        bounds = []
        for i in range(n):
            bounds.extend([(0.0, 1.0), (0.0, 1.0), (1e-5, 0.5)])

        try:
            res = minimize(
                objective, 
                x0, 
                method='SLSQP', 
                constraints={'type': 'ineq', 'fun': constraint_func},
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    vars_opt = res.x
                    best_centers = np.column_stack([vars_opt[0::3], vars_opt[1::3]])
                    best_radii = vars_opt[2::3]
                    best_score = score
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safety check and tiny shrinkage for tolerance
    best_radii = np.maximum(1e-6, best_radii - 1e-8)
    for i in range(n):
        best_centers[i, 0] = np.clip(best_centers[i, 0], best_radii[i], 1.0 - best_radii[i])
        best_centers[i, 1] = np.clip(best_centers[i, 1], best_radii[i], 1.0 - best_radii[i])

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
