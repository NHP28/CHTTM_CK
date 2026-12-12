"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial guess using a perturbed hexagonal/triangular grid
    k = int(np.ceil(np.sqrt(n)))
    dx = 1.0 / (k + 0.8)
    dy = np.sqrt(3) / 2 * dx
    
    centers = []
    for j in range(k + 1):
        for i in range(k + 1):
            if len(centers) >= n:
                break
            x = (i + 0.5) * dx + (0.5 * dx if j % 2 == 1 else 0.0)
            y = (j + 0.5) * dy
            if x > 0 and x < 1 and y > 0 and y < 1:
                centers.append([x, y])
    
    # If we need more or didn't get enough, fallback to simple grid
    if len(centers) < n:
        centers = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    centers.append([(i + 0.5) / k, (j + 0.5) / k])
                    
    centers = np.array(centers[:n], dtype=float)
    # Add slight random jitter
    np.random.seed(42)
    centers += np.random.uniform(-0.005, 0.005, centers.shape)
    
    # Clip to be safely inside
    radii = np.full(n, 0.04)
    for i in range(n):
        r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
        radii[i] = max(0.01, r * 0.4)

    # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    x0 = np.concatenate([centers[:, 0], centers[:, 1], radii])

    def objective(var):
        r = var[2*n:]
        # Maximize sum of radii, penalize variance slightly to avoid lopsided degeneracies
        return -np.sum(r) + 0.01 * np.sum((r - np.mean(r))**2)

    def constraints_func(var):
        xs = var[:n]
        ys = var[n:2*n]
        rs = var[2*n:]
        
        cons = []
        # Containment constraints
        for i in range(n):
            cons.append(xs[i] - rs[i])
            cons.append(1 - rs[i] - xs[i])
            cons.append(ys[i] - rs[i])
            cons.append(1 - rs[i] - ys[i])
            cons.append(rs[i] - 1e-4) # radius > 0
            
        # Non-overlap constraints (vectorized or looped efficiently)
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.sqrt((xs[i] - xs[j])**2 + (ys[i] - ys[j])**2)
                cons.append(dist - (rs[i] + rs[j]))
                
        return np.array(cons)

    # Time-budget aware optimization
    elapsed = time.perf_counter() - start_time
    remaining_time = max(0.5, time_budget - elapsed - 0.5)

    try:
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            constraints={'type': 'ineq', 'fun': constraints_func},
            options={'maxiter': 300, 'ftol': 1e-7, 'disp': False}
        )
        if res.success or res.fun < objective(x0):
            best_x = res.x
            centers_opt = np.column_stack((best_x[:n], best_x[n:2*n]))
            radii_opt = np.maximum(1e-6, best_x[2*n:])
            
            # Verify validity strictly with tolerance
            valid = True
            for i in range(n):
                r = radii_opt[i]
                cx, cy = centers_opt[i]
                if cx - r < -1e-9 or cx + r > 1 + 1e-9 or cy - r < -1e-9 or cy + r > 1 + 1e-9:
                    valid = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers_opt[i] - centers_opt[j])
                    if d < radii_opt[i] + radii_opt[j] - 1e-9:
                        valid = False
            if valid:
                return centers_opt, radii_opt
    except Exception:
        pass

    # Fallback to safe grid packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / (k + 0.5)
    grid_centers = []
    for i in range(k):
        for j in range(k):
            if len(grid_centers) < n:
                grid_centers.append([(i + 0.5) / k, (j + 0.5) / k])
    centers = np.array(grid_centers[:n])
    radii = np.full(n, 0.4 / k)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
