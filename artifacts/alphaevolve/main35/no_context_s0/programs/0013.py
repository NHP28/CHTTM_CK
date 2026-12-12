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

    best_score_init = -1
    best_coords = None
    best_radii = None

    # Try different initialization strategies (hexagonal grid variants, jittered grids)
    num_seeds = 20
    for seed in range(num_seeds):
        if time.perf_counter() - start_time > 0.35 * time_budget:
            break
        rng = np.random.default_rng(seed + 100)
        
        k = int(np.ceil(np.sqrt(n)))
        # Randomize grid scaling factor
        scale = rng.uniform(0.7, 0.95)
        offset_x = rng.uniform(0.05, 0.25)
        offset_y = rng.uniform(0.05, 0.25)
        
        x = np.linspace(offset_x, 1.0 - offset_x, k)
        y = np.linspace(offset_y, 1.0 - offset_y, k)
        xx, yy = np.meshgrid(x, y)
        coords = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        
        # Add hexagonal staggering for alternate rows
        for i in range(k):
            if i % 2 == 1:
                for j in range(k):
                    idx = i * k + j
                    if idx < n:
                        coords[idx, 0] += 0.5 / k
        
        coords += rng.normal(0, 0.025, size=coords.shape)
        coords = np.clip(coords, 0.05, 0.95)
        
        # Fast iterative relaxation & greedy expansion
        radii = np.full(n, 0.01)
        for _ in range(50):
            # Push overlapping circles apart & enforce bounds
            for i in range(n):
                radii[i] = max(0.001, min(coords[i, 0], 1.0 - coords[i, 0], coords[i, 1], 1.0 - coords[i, 1]))
                for j in range(n):
                    if i != j:
                        d = np.linalg.norm(coords[i] - coords[j])
                        radii[i] = min(radii[i], d - radii[j])
            
            # Repulsion step
            fx = np.zeros(n)
            fy = np.zeros(n)
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(coords[i] - coords[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        overlap = min_d - d
                        if d > 1e-6:
                            nx, ny = (coords[j] - coords[i]) / d
                        else:
                            nx, ny = 1.0, 0.0
                        fx[i] -= nx * overlap * 0.5
                        fy[i] -= ny * overlap * 0.5
                        fx[j] += nx * overlap * 0.5
                        fy[j] += ny * overlap * 0.5
            coords[:, 0] += fx
            coords[:, 1] += fy
            coords = np.clip(coords, 0.05, 0.95)

        # Final greedy radius expansion for this seed
        for _ in range(40):
            updated = False
            for i in range(n):
                max_r = min(coords[i, 0], 1.0 - coords[i, 0], coords[i, 1], 1.0 - coords[i, 1])
                for j in range(n):
                    if i != j:
                        d = np.linalg.norm(coords[i] - coords[j])
                        max_r = min(max_r, d - radii[j])
                if max_r > radii[i]:
                    radii[i] = max_r
                    updated = True
            if not updated:
                break
                
        score = np.sum(radii)
        if score > best_score_init:
            best_score_init = score
            best_coords = coords
            best_radii = radii

    coords = best_coords
    init_r = best_radii

    # Decision variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
    x0 = np.hstack([coords.ravel(), init_r])

    # Bounds: centers in [0.001, 0.999], radii in [1e-4, 0.5]
    bounds = [(0.001, 0.999)] * (2 * n) + [(1e-4, 0.5)] * n

    # Objective: maximize sum of radii -> minimize negative sum
    def objective(var):
        radii = var[2 * n :]
        return -np.sum(radii)

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    pair_i = np.array([p[0] for p in pairs])
    pair_j = np.array([p[1] for p in pairs])

    def constraints_fun(var):
        centers = var[: 2 * n].reshape(n, 2)
        radii = var[2 * n :]
        
        c1 = centers[:, 0] - radii
        c2 = 1.0 - centers[:, 0] - radii
        c3 = centers[:, 1] - radii
        c4 = 1.0 - centers[:, 1] - radii
        
        ci = centers[pair_i]
        cj = centers[pair_j]
        dists = np.linalg.norm(ci - cj, axis=1)
        rad_sum = radii[pair_i] + radii[pair_j]
        non_ov = dists - rad_sum
        
        return np.concatenate([c1, c2, c3, c4, non_ov])

    constraints = [{'type': 'ineq', 'fun': constraints_fun}]

    elapsed = time.perf_counter() - start_time
    rem_time = time_budget - elapsed
    maxiter = 500 if rem_time > 4.0 else 200

    options = {'maxiter': maxiter, 'ftol': 1e-9, 'disp': False}
    
    try:
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options=options,
        )
        if res.success or res.fun < -1e-5:
            best_var = res.x
        else:
            best_var = x0
    except Exception:
        best_var = x0

    centers = best_var[: 2 * n].reshape(n, 2)
    radii = best_var[2 * n :]

    # Further greedy expansion phase after optimization to push radii as large as possible safely
    for _ in range(60):
        updated = False
        for i in range(n):
            max_r = min(centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for j in range(n):
                if i != j:
                    d = np.linalg.norm(centers[i] - centers[j])
                    max_r = min(max_r, d - radii[j])
            if max_r > radii[i] + 1e-12:
                radii[i] = max_r
                updated = True
        if not updated:
            break

    # Final safety check and iterative projection to ensure strict validity
    for _ in range(20):
        valid = True
        for i in range(n):
            radii[i] = max(1e-5, radii[i])
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])

            if centers[i, 0] - radii[i] < 0:
                radii[i] = centers[i, 0] - 1e-9
            if 1.0 - centers[i, 0] - radii[i] < 0:
                radii[i] = 1.0 - centers[i, 0] - 1e-9
            if centers[i, 1] - radii[i] < 0:
                radii[i] = centers[i, 1] - 1e-9
            if 1.0 - centers[i, 1] - radii[i] < 0:
                radii[i] = 1.0 - centers[i, 1] - 1e-9

        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                min_d = radii[i] + radii[j]
                if d < min_d - 1e-12:
                    overlap = (min_d - d) / 2.0 + 2e-11
                    radii[i] = max(1e-5, radii[i] - overlap)
                    radii[j] = max(1e-5, radii[j] - overlap)
                    valid = False
        if valid:
            break

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
