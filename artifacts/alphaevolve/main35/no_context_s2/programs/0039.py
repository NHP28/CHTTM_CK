"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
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
    for j in range(k + 1):
        for i in range(k + 1):
            if len(c1) >= n: break
            x = (i + 1) * dx + (0.5 * dx if j % 2 == 1 else 0.0)
            y = (j + 1) * dy
            c1.append([x, y])
    if len(c1) >= n:
        candidates.append(np.array(c1[:n], dtype=float))
        
    # 2. Hexagonal-like arrangement 2 (different scaling)
    dx2 = 1.0 / (k + 1.8)
    dy2 = np.sqrt(3) / 2 * dx2
    c2 = []
    for j in range(k + 1):
        for i in range(k + 1):
            if len(c2) >= n: break
            x = (i + 1) * dx2 + (0.5 * dx2 if j % 2 == 1 else 0.0)
            y = (j + 1) * dy2
            c2.append([x, y])
    if len(c2) >= n:
        candidates.append(np.array(c2[:n], dtype=float))

    # 3. Regular grid
    xs = np.linspace(0.1, 0.9, k)
    ys = np.linspace(0.1, 0.9, k)
    xx, yy = np.meshgrid(xs, ys)
    c3 = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    candidates.append(c3)
    
    # 4. Concentric ring / spiral or packed layout perturbations
    c4 = []
    for i in range(n):
        angle = 2.0 * np.pi * i / (n * 0.618033988749895)
        radius_scale = 0.4 * np.sqrt(i + 1) / np.sqrt(n)
        c4.append([0.5 + radius_scale * np.cos(angle), 0.5 + radius_scale * np.sin(angle)])
    c4 = np.clip(np.array(c4), 0.05, 0.95)
    candidates.append(c4)

    for cand_idx, centers_init in enumerate(candidates):
        if time.perf_counter() - start_time > time_budget * 0.65:
            break
            
        centers = centers_init.copy()
        if cand_idx > 0:
            centers += rng.uniform(-0.02, 0.02, size=centers.shape)
            centers = np.clip(centers, 0.05, 0.95)
        
        # Physics relaxation with stronger repulsion for better initial packing
        for _ in range(150):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-12
            np.fill_diagonal(dist, np.inf)
            min_dist = 0.08
            overlap = min_dist - dist
            overlap = np.maximum(0, overlap)
            dir_vec = diff / dist[..., None]
            pair_force = np.sum(dir_vec * overlap[..., None], axis=1)
            centers += 0.05 * pair_force
            
            # Boundary repulsion
            for i in range(n):
                centers[i, 0] = max(0.05, min(0.95, centers[i, 0]))
                centers[i, 1] = max(0.05, min(0.95, centers[i, 1]))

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
            return -np.sum(var[2*n:])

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
                cons.append(rs[i] - 1e-6)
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
                options={'maxiter': 300, 'ftol': 1e-9, 'disp': False}
            )
            if res.success or res.fun < 0:
                best_x = res.x
                centers_opt = np.column_stack((best_x[:n], best_x[n:2*n]))
                radii_opt = np.maximum(1e-6, best_x[2*n:])
                
                # Strict post-processing expansion of radii to maximize total sum safely
                diff = centers_opt[:, None, :] - centers_opt[None, :, :]
                dist = np.sqrt(np.sum(diff**2, axis=-1))
                np.fill_diagonal(dist, np.inf)
                r_bound = np.minimum(
                    np.minimum(centers_opt[:, 0], 1.0 - centers_opt[:, 0]),
                    np.minimum(centers_opt[:, 1], 1.0 - centers_opt[:, 1])
                )
                for _ in range(25):
                    r_other = np.minimum(r_bound, np.min(dist - radii_opt[None, :], axis=1) - 1e-9)
                    radii_opt = np.maximum(1e-6, np.minimum(r_bound, r_other))
                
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
