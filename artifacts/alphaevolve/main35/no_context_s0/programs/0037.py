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

    # Try diverse initialization layouts (hexagonal grid variants, jittered grids, staggered rows, spiral/polar)
    num_seeds = 75
    for seed in range(num_seeds):
        if time.perf_counter() - start_time > 0.32 * time_budget:
            break
        rng = np.random.default_rng(seed + 1337)
        
        k = int(np.ceil(np.sqrt(n)))
        offset_x = rng.uniform(0.06, 0.24)
        offset_y = rng.uniform(0.06, 0.24)
        
        x = np.linspace(offset_x, 1.0 - offset_x, k)
        y = np.linspace(offset_y, 1.0 - offset_y, k)
        xx, yy = np.meshgrid(x, y)
        coords = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        
        # Hexagonal staggering or diagonal shear
        if seed % 4 != 0:
            for i in range(k):
                if i % 2 == 1:
                    for j in range(k):
                        idx = i * k + j
                        if idx < n:
                            coords[idx, 0] += rng.uniform(0.45, 0.55) / k
        if seed % 4 == 2:
            # Shear transformation
            coords[:, 0] += 0.1 * coords[:, 1]

        coords += rng.normal(0, rng.uniform(0.01, 0.05), size=coords.shape)
        coords = np.clip(coords, 0.03, 0.97)
        
        # Fast iterative relaxation & greedy expansion
        radii = np.full(n, 0.01)
        for _ in range(60):
            for i in range(n):
                radii[i] = max(0.001, min(coords[i, 0], 1.0 - coords[i, 0], coords[i, 1], 1.0 - coords[i, 1]))
                for j in range(n):
                    if i != j:
                        d = np.linalg.norm(coords[i] - coords[j])
                        radii[i] = min(radii[i], d - radii[j])
            
            # Repulsion step with adaptive forces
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
                        fx[i] -= nx * overlap * 0.6
                        fy[i] -= ny * overlap * 0.6
                        fx[j] += nx * overlap * 0.6
                        fy[j] += ny * overlap * 0.6
            coords[:, 0] += fx
            coords[:, 1] += fy
            coords = np.clip(coords, 0.03, 0.97)

        # Final greedy radius expansion for this seed
        for _ in range(80):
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

    x0 = np.hstack([coords.ravel(), init_r])
    bounds = [(0.0005, 0.9995)] * (2 * n) + [(1e-4, 0.5)] * n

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

    # Try multiple optimization restarts if time allows
    best_var = x0
    best_obj = np.sum(init_r)

    restart_seeds = [42, 123, 7, 999, 2024, 888, 555]
    for r_idx, r_seed in enumerate(restart_seeds):
        if time.perf_counter() - start_time > 0.88 * time_budget:
            break
        
        if r_idx > 0:
            rng_r = np.random.default_rng(r_seed)
            jittered_coords = np.clip(coords + rng_r.normal(0, 0.012, size=coords.shape), 0.02, 0.98)
            curr_x0 = np.hstack([jittered_coords.ravel(), init_r * 0.94])
        else:
            curr_x0 = x0

        elapsed = time.perf_counter() - start_time
        rem_time = time_budget - elapsed
        maxiter = 800 if rem_time > 3.0 else 300

        options = {'maxiter': maxiter, 'ftol': 1e-11, 'disp': False}
        
        try:
            res = minimize(
                objective,
                curr_x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options=options,
            )
            if res.success or res.fun < -1e-5:
                obj_val = -res.fun
                if obj_val > best_obj:
                    best_obj = obj_val
                    best_var = res.x
        except Exception:
            pass

    centers = best_var[: 2 * n].reshape(n, 2)
    radii = best_var[2 * n :]

    # Further greedy expansion phase after optimization to push radii as large as possible safely
    for _ in range(200):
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
    for _ in range(50):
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
                    overlap = (min_d - d) / 2.0 + 1e-11
                    radii[i] = max(1e-5, radii[i] - overlap)
                    radii[j] = max(1e-5, radii[j] - overlap)
                    valid = False
        if valid:
            break

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
