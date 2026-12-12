"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    rng = np.random.default_rng(42)
    
    best_centers = None
    best_radii = None
    max_sum_r = -1.0
    
    k = int(np.ceil(np.sqrt(n)))
    
    # Generate multiple candidate initial configurations
    # Candidate 1: Hexagonal grid with jitter
    dx = 1.0 / (k + 1)
    dy = np.sqrt(3) / 2 * dx
    centers_hex = []
    for j in range(k + 2):
        for i in range(k + 2):
            if len(centers_hex) >= n:
                break
            x = (i + 1) * dx + (0.5 * dx if j % 2 == 1 else 0.0)
            y = (j + 1) * dy
            if x < 1 and y < 1:
                centers_hex.append([x, y])
    centers_hex = np.array(centers_hex[:n], dtype=float)
    while len(centers_hex) < n:
        centers_hex = np.vstack([centers_hex, [rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)]])
        
    # Candidate 2: Square grid
    grid_centers = []
    for i in range(k):
        for j in range(k):
            if len(grid_centers) < n:
                grid_centers.append([(i + 0.5) / k, (j + 0.5) / k])
    centers_square = np.array(grid_centers[:n])
    while len(centers_square) < n:
        centers_square = np.vstack([centers_square, [rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)]])

    # Candidate 3: Random uniform
    centers_rand = rng.uniform(0.1, 0.9, size=(n, 2))

    candidates = [centers_hex, centers_square, centers_rand]

    for init_centers in candidates:
        if time.perf_counter() - start_time > time_budget * 0.5:
            break
            
        centers = init_centers.copy()
        radii_init = np.full(n, 0.03)
        
        # Physics-based relaxation
        for _ in range(120):
            forces = np.zeros_like(centers)
            for i in range(n):
                r = radii_init[i]
                forces[i, 0] += max(0, r - centers[i, 0]) - max(0, centers[i, 0] + r - 1)
                forces[i, 1] += max(0, r - centers[i, 1]) - max(0, centers[i, 1] + r - 1)
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-12
            min_dist = radii_init[:, None] + radii_init[None, :]
            overlap = min_dist - dist
            np.fill_diagonal(overlap, 0)
            overlap = np.maximum(0, overlap)
            dir_vec = diff / dist[..., None]
            pair_force = np.sum(dir_vec * overlap[..., None], axis=1)
            
            centers += 0.05 * pair_force
            current_r = 0.02
            centers[:, 0] = np.clip(centers[:, 0], current_r, 1 - current_r)
            centers[:, 1] = np.clip(centers[:, 1], current_r, 1 - current_r)

        radii = np.zeros(n)
        for i in range(n):
            max_r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for j in range(n):
                if i != j:
                    d = np.linalg.norm(centers[i] - centers[j])
                    max_r = min(max_r, d / 2.0)
            radii[i] = max(0.01, max_r * 0.9)

        x0 = np.concatenate([centers[:, 0], centers[:, 1], radii])

        def objective(var):
            r = var[2*n:]
            return -np.sum(r) + 0.001 * np.sum((r - np.mean(r))**2)

        def constraints_func(var):
            xs = var[:n]
            ys = var[n:2*n]
            rs = var[2*n:]
            
            cons = []
            for i in range(n):
                cons.append(xs[i] - rs[i])
                cons.append(1 - rs[i] - xs[i])
                cons.append(ys[i] - rs[i])
                cons.append(1 - rs[i] - ys[i])
                cons.append(rs[i] - 1e-5)
                
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.sqrt((xs[i] - xs[j])**2 + (ys[i] - ys[j])**2)
                    cons.append(dist - (rs[i] + rs[j]))
                    
            return np.array(cons)

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                options={'maxiter': 250, 'ftol': 1e-7, 'disp': False}
            )
            if res.success or res.fun < 0:
                best_x = res.x
                centers_opt = np.column_stack((best_x[:n], best_x[n:2*n]))
                radii_opt = np.maximum(1e-6, best_x[2*n:])
                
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
                    s = np.sum(radii_opt)
                    if s > max_sum_r:
                        max_sum_r = s
                        best_centers = centers_opt
                        best_radii = radii_opt
        except Exception:
            pass

    # Greedy individual growth post-processing
    if best_centers is not None:
        centers_opt = best_centers
        radii_opt = best_radii
        for _ in range(100):
            if time.perf_counter() - start_time > time_budget - 0.2:
                break
            improved = False
            for i in range(n):
                max_r = min(centers_opt[i, 0], 1 - centers_opt[i, 0], centers_opt[i, 1], 1 - centers_opt[i, 1])
                for j in range(n):
                    if i == j:
                        continue
                    d = np.linalg.norm(centers_opt[i] - centers_opt[j])
                    max_r = min(max_r, d - radii_opt[j])
                if max_r > radii_opt[i]:
                    radii_opt[i] = radii_opt[i] * 0.4 + max_r * 0.6
                    improved = True
            if not improved:
                break
        return centers_opt, radii_opt

    # Fallback to safe grid packing if optimization fails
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
