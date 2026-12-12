"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Try a few initialization strategies and pick the best initial valid/near-valid one
    best_init_centers = None
    best_init_radii = None
    best_init_score = -1.0

    angles = [0.0, np.pi/12, np.pi/6]
    for angle in angles:
        # Generate initial guess using a rotated perturbed hexagonal grid
        k = int(np.ceil(np.sqrt(n)))
        dx = 1.0 / (k + 0.8)
        dy = np.sqrt(3) / 2 * dx
        
        centers = []
        for j in range(k + 2):
            for i in range(k + 2):
                if len(centers) >= n:
                    break
                x = (i + 0.5) * dx + (0.5 * dx if j % 2 == 1 else 0.0)
                y = (j + 0.5) * dy
                # Rotate around center (0.5, 0.5)
                rx = 0.5 + (x - 0.5) * np.cos(angle) - (y - 0.5) * np.sin(angle)
                ry = 0.5 + (x - 0.5) * np.sin(angle) + (y - 0.5) * np.cos(angle)
                if 0.05 <= rx <= 0.95 and 0.05 <= ry <= 0.95:
                    centers.append([rx, ry])
        
        if len(centers) < n:
            # Fallback grid filling
            centers = []
            for i in range(k):
                for j in range(k):
                    if len(centers) < n:
                        centers.append([(i + 0.5) / k, (j + 0.5) / k])
                        
        centers = np.array(centers[:n], dtype=float)
        if len(centers) < n:
            continue
            
        radii = np.full(n, 0.04)
        for i in range(n):
            r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = max(0.01, r * 0.4)
            
        score = np.sum(radii)
        if score > best_init_score:
            best_init_score = score
            best_init_centers = centers
            best_init_radii = radii

    if best_init_centers is not None:
        centers = best_init_centers
        radii = best_init_radii
    else:
        k = int(np.ceil(np.sqrt(n)))
        centers = np.array([[(i + 0.5) / k, (j + 0.5) / k] for i in range(k) for j in range(k)][:n], dtype=float)
        radii = np.full(n, 0.4 / k)

    # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    x0 = np.concatenate([centers[:, 0], centers[:, 1], radii])

    def objective(var):
        r = var[2*n:]
        # Maximize sum of radii, penalize variance slightly to avoid lopsidedness
        return -np.sum(r) + 0.005 * np.sum((r - np.mean(r))**2)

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
            
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.sqrt((xs[i] - xs[j])**2 + (ys[i] - ys[j])**2)
                cons.append(dist - (rs[i] + rs[j]))
                
        return np.array(cons)

    # Time-budget aware optimization
    elapsed = time.perf_counter() - start_time
    remaining_time = max(1.0, time_budget - elapsed - 0.5)

    try:
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            constraints={'type': 'ineq', 'fun': constraints_func},
            options={'maxiter': 350, 'ftol': 1e-7, 'disp': False}
        )
        if res.success or res.fun < objective(x0):
            best_x = res.x
            centers_opt = np.column_stack((best_x[:n], best_x[n:2*n]))
            radii_opt = np.maximum(1e-6, best_x[2*n:])
            
            # Verify validity strictly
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
