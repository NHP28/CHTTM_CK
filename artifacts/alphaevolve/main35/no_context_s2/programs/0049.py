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
    
    candidates = []
    
    # 1. Hexagonal-like arrangement 1
    dx = 1.0 / (k + 1.2)
    dy = np.sqrt(3) / 2 * dx
    c1 = []
    for j in range(k + 2):
        for i in range(k + 2):
            if len(c1) >= n: break
            x = (i + 0.5) * dx + (0.5 * dx if j % 2 == 1 else 0.0)
            y = (j + 0.5) * dy
            c1.append([x, y])
    if len(c1) >= n:
        candidates.append(np.array(c1[:n], dtype=float))
        
    # 2. Hexagonal-like arrangement 2 (different scaling)
    dx2 = 1.0 / (k + 1.8)
    dy2 = np.sqrt(3) / 2 * dx2
    c2 = []
    for j in range(k + 2):
        for i in range(k + 2):
            if len(c2) >= n: break
            x = (i + 0.5) * dx2 + (0.5 * dx2 if j % 2 == 1 else 0.0)
            y = (j + 0.5) * dy2
            c2.append([x, y])
    if len(c2) >= n:
        candidates.append(np.array(c2[:n], dtype=float))

    # 3. Regular grid with jitter
    xs = np.linspace(0.08, 0.92, k + 1)
    ys = np.linspace(0.08, 0.92, k + 1)
    xx, yy = np.meshgrid(xs, ys)
    c3 = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    candidates.append(c3)

    # 4. Concentric / spiral or alternative layout
    angles = np.linspace(0, 2 * np.pi * (n // 3), n, endpoint=False)
    radii_spiral = np.linspace(0.1, 0.4, n)
    c4 = np.column_stack([0.5 + radii_spiral * np.cos(angles), 0.5 + radii_spiral * np.sin(angles)])
    candidates.append(c4)

    for cand_idx, centers_init in enumerate(candidates):
        if time.perf_counter() - start_time > time_budget * 0.75:
            break
            
        centers = centers_init.copy()
        centers += rng.uniform(-0.01, 0.01, size=centers.shape)
        centers = np.clip(centers, 0.05, 0.95)
        
        # Physics relaxation
        for _ in range(200):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-12
            min_dist = 0.035
            overlap = min_dist - dist
            np.fill_diagonal(overlap, 0)
            overlap = np.maximum(0, overlap)
            dir_vec = diff / dist[..., None]
            pair_force = np.sum(dir_vec * overlap[..., None], axis=1)
            centers += 0.03 * pair_force
            centers[:, 0] = np.clip(centers[:, 0], 0.05, 0.95)
            centers[:, 1] = np.clip(centers[:, 1], 0.05, 0.95)

        # Initial radii estimation
        radii = np.zeros(n)
        for i in range(n):
            max_r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for j in range(n):
                if i != j:
                    d = np.linalg.norm(centers[i] - centers[j])
                    max_r = min(max_r, d / 2.0)
            radii[i] = max(0.01, max_r * 0.95)

        x0 = np.concatenate([centers[:, 0], centers[:, 1], radii])

        def objective(var):
            rs = var[2*n:]
            # Maximize sum of radii, penalizing variance slightly for well-distributed sizes
            return -np.sum(rs) + 0.005 * np.sum((rs - np.mean(rs))**2)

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
                options={'maxiter': 400, 'ftol': 1e-9, 'disp': False}
            )
            if res.success or res.fun < objective(x0):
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

    if best_centers is not None:
        # Multi-pass greedy post-processing growth
        for _ in range(100):
            if time.perf_counter() - start_time > time_budget - 0.05:
                break
            improved = False
            for i in range(n):
                max_r = min(best_centers[i, 0], 1 - best_centers[i, 0], best_centers[i, 1], 1 - best_centers[i, 1])
                for j in range(n):
                    if i == j: continue
                    d = np.linalg.norm(best_centers[i] - best_centers[j])
                    max_r = min(max_r, d - best_radii[j])
                if max_r > best_radii[i] + 1e-8:
                    best_radii[i] = best_radii[i] * 0.1 + max_r * 0.9
                    improved = True
            if not improved:
                break
        return best_centers, best_radii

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
