"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple candidate initial packings (different layouts/perturbations)
    candidates = []
    
    # 1. Hexagonal/triangular-like grid
    k = int(np.ceil(np.sqrt(n)))
    dx = 1.0 / (k + 0.5)
    dy = np.sqrt(3) / 2 * dx
    centers1 = []
    for j in range(k + 1):
        for i in range(k + 1):
            x = (i + 0.5) * dx + (0.5 * dx if j % 2 == 1 else 0.0)
            y = (j + 0.5) * dy
            if x <= 1.0 and y <= 1.0:
                centers1.append([x, y])
    if len(centers1) >= n:
        candidates.append(np.array(centers1[:n], dtype=float))

    # 2. Square grid with slight jitter
    centers2 = []
    for i in range(k):
        for j in range(k):
            centers2.append([(i + 0.5) / k, (j + 0.5) / k])
    candidates.append(np.array(centers2[:n], dtype=float))

    # 3. Spiral / Vogel's or random jittered grid
    rng = np.random.default_rng(42)
    centers3 = rng.uniform(0.2, 0.8, size=(n, 2))
    candidates.append(centers3)

    best_packing = None
    best_score = -1.0

    for init_centers in candidates:
        if len(init_centers) != n:
            init_centers = init_centers[:n]
            # pad if needed
            while len(init_centers) < n:
                init_centers = np.vstack([init_centers, [[0.5, 0.5]]])

        # Initialize radii safely
        radii = np.zeros(n)
        for i in range(n):
            radii[i] = min(init_centers[i, 0], 1 - init_centers[i, 0], init_centers[i, 1], 1 - init_centers[i, 1], 0.1)
            radii[i] = max(0.01, radii[i] * 0.4)

        x0 = np.concatenate([init_centers[:, 0], init_centers[:, 1], radii])

        def objective(var):
            r = var[2*n:]
            return -np.sum(r)

        # Vectorized constraint function for speed
        def constraints_func(var):
            xs = var[:n]
            ys = var[n:2*n]
            rs = var[2*n:]
            
            # Boundary constraints: xs - rs >= 0, 1 - xs - rs >= 0, etc.
            b_left = xs - rs
            b_right = 1.0 - xs - rs
            b_bottom = ys - rs
            b_top = 1.0 - ys - rs
            r_pos = rs - 1e-6
            
            # Pairwise distances
            dx = xs[:, None] - xs[None, :]
            dy = ys[:, None] - ys[None, :]
            dists = np.sqrt(dx**2 + dy**2 + 1e-16)
            
            # Extract upper triangle of distance - (r_i + r_j)
            triu_i, triu_j = np.triu_indices(n, k=1)
            pair_dists = dists[triu_i, triu_j] - (rs[triu_i] + rs[triu_j])
            
            return np.concatenate([b_left, b_right, b_bottom, b_top, r_pos, pair_dists])

        # Check time before running optimizer
        if time.perf_counter() - start_time > time_budget * 0.7:
            break

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                options={'maxiter': 150, 'ftol': 1e-7, 'disp': False}
            )
            if res.success or res.fun < -best_score:
                best_x = res.x
                c_opt = np.column_stack((best_x[:n], best_x[n:2*n]))
                r_opt = best_x[2*n:]
                
                # Strict validation with tolerance 1e-9
                valid = True
                for i in range(n):
                    r = r_opt[i]
                    cx, cy = c_opt[i]
                    if r <= 0 or cx - r < -1e-9 or cx + r > 1 + 1e-9 or cy - r < -1e-9 or cy + r > 1 + 1e-9:
                        valid = False
                        break
                if valid:
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.linalg.norm(c_opt[i] - c_opt[j])
                            if d < r_opt[i] + r_opt[j] - 1e-9:
                                valid = False
                                break
                        if not valid:
                            break
                if valid:
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt, r_opt)
        except Exception:
            continue

    if best_packing is not None:
        return best_packing

    # Fallback to safe grid packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / (k + 0.5)
    grid_centers = []
    for i in range(k):
        for j in range(k):
            if len(grid_centers) < n:
                grid_centers.append([(i + 0.5) / k, (j + 0.5) / k])
    centers = np.array(grid_centers[:n])
    radii = np.full(n, max(1e-6, 0.4 / k))
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
