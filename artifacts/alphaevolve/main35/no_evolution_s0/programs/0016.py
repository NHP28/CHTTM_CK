"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def _is_valid(centers, radii, tol=1e-9):
    n = len(radii)
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    if np.any(centers - radii < -tol) or np.any(centers + radii > 1 + tol):
        return False
    # Check pairwise distances
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dist, np.inf)
    r_sum = radii[:, None] + radii[None, :]
    if np.any(dist < r_sum - tol):
        return False
    return True

def _repair(centers, radii, tol=1e-9):
    # Ensure all constraints are met strictly
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    n = len(radii)
    for _ in range(5):
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-16)
        r_sum = radii[:, None] + radii[None, :]
        violation = r_sum - dist
        np.fill_diagonal(violation, 0)
        violation = np.maximum(0, violation)
        if np.max(violation) < tol:
            break
        # push apart overlapping pairs
        for i in range(n):
            for j in range(i + 1, n):
                v = violation[i, j]
                if v > 0:
                    d_ij = dist[i, j]
                    if d_ij > 1e-12:
                        dir_vec = (centers[j] - centers[i]) / d_ij
                        shift = v * 0.5 * dir_vec
                        centers[i] -= shift
                        centers[j] += shift
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    
    # Scale radii down if any overlap remains
    for _ in range(10):
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        max_ov = np.max(r_sum - dist)
        if max_ov <= tol:
            break
        radii -= max_ov * 0.6 + 1e-8
        radii = np.maximum(radii, 1e-5)
    
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    return centers, radii

def _optimize_layout(centers, radii, time_limit):
    n = len(radii)
    x0 = np.concatenate([centers.flatten(), radii])

    # Bounds
    bounds = []
    for i in range(n):
        bounds.append((0.0, 1.0))
    for i in range(n):
        bounds.append((0.0, 1.0))
    for i in range(n):
        bounds.append((1e-4, 0.5))

    # Constraints
    # 1. Box constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
    # 2. Pairwise distance: dist(c_i, c_j) >= r_i + r_j
    
    def constraint_func(x):
        c = x[:2*n].reshape((n, 2))
        r = x[2*n:]
        cons = []
        # Box constraints
        cons.append(c[:, 0] - r)
        cons.append(1.0 - r - c[:, 0])
        cons.append(c[:, 1] - r)
        cons.append(1.0 - r - c[:, 1])
        
        # Pairwise distance constraints
        diff = c[:, None, :] - c[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-16)
        r_sum = r[:, None] + r[None, :]
        
        # Upper triangle pairs
        iu1, iu2 = np.triu_indices(n, k=1)
        pairwise = dist[iu1, iu2] - r_sum[iu1, iu2]
        cons.append(pairwise)
        
        return np.concatenate([con.flatten() for con in cons])

    def objective(x):
        r = x[2*n:]
        return -np.sum(r)

    # We use SLSQP with a strict time limit via callback
    start_time = time.perf_counter()
    
    def callback(xk):
        if time.perf_counter() - start_time > time_limit:
            raise StopIteration("Time limit reached")

    try:
        res = scipy.optimize.minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints={'type': 'ineq', 'fun': constraint_func},
            callback=callback,
            options={'maxiter': 200, 'ftol': 1e-6}
        )
        opt_x = res.x
    except (StopIteration, Exception):
        opt_x = x0

    opt_c = opt_x[:2*n].reshape((n, 2))
    opt_r = opt_x[2*n:]
    opt_c, opt_r = _repair(opt_c, opt_r)
    return opt_c, opt_r

def construct_packing(n, time_budget):
    start_total = time.perf_counter()

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Generate initial candidates
    candidates = []

    # Candidate 1: Grid
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    c_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    r_grid = np.full(n, r)
    candidates.append((c_grid, r_grid))

    # Candidate 2: Perturbed / Hex-ish layout
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radii_init = np.full(n, 0.08)
    centers_init = np.stack([0.5 + 0.3 * np.cos(angles), 0.5 + 0.3 * np.sin(angles)], axis=-1)
    candidates.append((centers_init, radii_init))

    # Candidate 3: Random valid-ish
    np.random.seed(42)
    c_rand = np.random.uniform(0.15, 0.85, size=(n, 2))
    r_rand = np.full(n, 0.05)
    candidates.append((c_rand, r_rand))

    # Candidate 4: Corners + center
    c_list = []
    r_list = []
    # 4 corners with larger circles
    corner_r = 0.18
    c_list.append([corner_r, corner_r]); r_list.append(corner_r)
    c_list.append([1-corner_r, corner_r]); r_list.append(corner_r)
    c_list.append([corner_r, 1-corner_r]); r_list.append(corner_r)
    c_list.append([1-corner_r, 1-corner_r]); r_list.append(corner_r)
    # Fill the rest randomly or on grid
    while len(c_list) < n:
        c_list.append([np.random.uniform(0.25, 0.75), np.random.uniform(0.25, 0.75)])
        r_list.append(0.06)
    candidates.append((np.array(c_list), np.array(r_list)))

    # Evaluate and optimize candidates within time budget
    time_per_candidate = max(0.1, (time_budget - 0.2) / max(1, len(candidates)))

    for c, r in candidates:
        if time.perf_counter() - start_total > time_budget - 0.1:
            break
        c_rep, r_rep = _repair(c, r)
        if _is_valid(c_rep, r_rep):
            score = np.sum(r_rep)
            if score > best_score:
                best_score = score
                best_centers = c_rep
                best_radii = r_rep

        # Optimize
        try:
            opt_c, opt_r = _optimize_layout(c, r, time_per_candidate)
            if _is_valid(opt_c, opt_r):
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_r
        except Exception:
            pass

    # If time permits, run perturbations of the best so far
    while time.perf_counter() - start_total < time_budget - 0.1 and best_centers is not None:
        noise = np.random.normal(0, 0.02, size=best_centers.shape)
        pert_c = np.clip(best_centers + noise, best_radii[:, None], 1.0 - best_radii[:, None])
        pert_r = best_radii * np.random.uniform(0.95, 1.05, size=n)
        pert_c, pert_r = _repair(pert_c, pert_r)
        
        try:
            opt_c, opt_r = _optimize_layout(pert_c, pert_r, 0.5)
            if _is_valid(opt_c, opt_r):
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_r
        except Exception:
            break
        break

    if best_centers is None or not _is_valid(best_centers, best_radii):
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = _repair(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
