"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize


def _pack_cost(vars_arr, n):
    # We maximize sum of radii, so minimize negative sum
    return -np.sum(vars_arr[2*n:])


def _pack_constraints(vars_arr, n):
    centers = vars_arr[:2*n].reshape((n, 2))
    radii = vars_arr[2*n:]
    
    # 1. Containment constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
    # i.e., x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
    containment = []
    for i in range(n):
        x, y = centers[i]
        r = radii[i]
        containment.extend([x - r, 1.0 - x - r, y - r, 1.0 - y - r])
        
    # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
    # i.e., dist^2 - (r_i + r_j)^2 >= 0
    overlaps = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = centers[i, 0] - centers[j, 0]
            dy = centers[i, 1] - centers[j, 1]
            dist_sq = dx * dx + dy * dy
            r_sum = radii[i] + radii[j]
            overlaps.append(dist_sq - r_sum * r_sum)
            
    return np.concatenate([containment, overlaps])


def _check_valid(centers, radii, n):
    tol = 1e-9
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    # Containment
    if np.any(centers[:, 0] - radii < -tol) or np.any(centers[:, 0] + radii > 1.0 + tol):
        return False
    if np.any(centers[:, 1] - radii < -tol) or np.any(centers[:, 1] + radii > 1.0 + tol):
        return False
    # Overlaps
    for i in range(n):
        for j in range(i + 1, n):
            dx = centers[i, 0] - centers[j, 0]
            dy = centers[i, 1] - centers[j, 1]
            dist = np.sqrt(dx * dx + dy * dy)
            if dist < (radii[i] + radii[j] - tol):
                return False
    return True


def _make_valid_and_scale(centers, radii, n):
    # Ensure strictly valid by shrinking and shifting if necessary
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    # Iteratively resolve overlaps and scale
    for _ in range(50):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist = np.sqrt(dx * dx + dy * dy)
                r_sum = radii[i] + radii[j]
                if dist < r_sum:
                    if dist < 1e-12:
                        # Push apart slightly
                        centers[i, 0] += 1e-4
                        dist = 1e-4
                    overlap = r_sum - dist
                    # Move both apart proportionally
                    factor = overlap / dist * 0.51
                    nx = dx / dist
                    ny = dy / dist
                    centers[i, 0] += nx * factor
                    centers[i, 1] += ny * factor
                    centers[j, 0] -= nx * factor
                    centers[j, 1] -= ny * factor
                    changed =True
        # Also clamp to bounds
        centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
        centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
        if not changed:
            break
            
    # Shrink radii slightly if any overlap remains
    for _ in range(20):
        valid = True
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist = np.sqrt(dx * dx + dy * dy)
                if dist < radii[i] + radii[j]:
                    valid = False
                    excess = (radii[i] + radii[j] - dist) * 0.505
                    radii[i] = max(1e-4, radii[i] - excess)
                    radii[j] = max(1e-4, radii[j] - excess)
        if valid:
            break
            
    return centers, radii


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Fallback initial packing
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / (k + 1)
    best_centers = np.array([[(i + 1) / (k + 1), (j + 1) / (k + 1)] for i in range(k) for j in range(k)][:n])
    best_radii = np.full(n, r_init * 0.9)
    best_centers, best_radii = _make_valid_and_scale(best_centers, best_radii, n)
    best_score = np.sum(best_radii)

    def generate_candidate_layout(seed_idx):
        np.random.seed(seed_idx)
        # Mix of diverse structures: varied radii, corners get larger circles
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.random.uniform(0.03, 0.12, size=n)
        
        # Place some near corners and edges for better packing
        if n >= 4:
            centers[0] = [radii[0] + 0.01, radii[0] + 0.01]
            centers[1] = [1.0 - radii[1] - 0.01, radii[1] + 0.01]
            centers[2] = [radii[2] + 0.01, 1.0 - radii[2] - 0.01]
            centers[3] = [1.0 - radii[3] - 0.01, 1.0 - radii[3] - 0.01]
            radii[:4] = np.clip(radii[:4], 0.08, 0.20)
            
        centers, radii = _make_valid_and_scale(centers, radii, n)
        return centers, radii

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        centers_init, radii_init = generate_candidate_layout(seed)
        seed += 1
        
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        bounds = []
        for i in range(n):
            bounds.append((radii_init[i]*0.1, 1.0 - radii_init[i]*0.1)) # x
        for i in range(n):
            bounds.append((radii_init[i]*0.1, 1.0 - radii_init[i]*0.1)) # y
        for i in range(n):
            bounds.append((1e-4, 0.4)) # r
            
        cons = {'type': 'ineq', 'fun': _pack_constraints, 'args': (n,)}
        
        try:
            res = scipy.optimize.minimize(
                _pack_cost,
                x0,
                args=(n,),
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 60, 'ftol': 1e-4}
            )
            if res.success or res.nit > 0:
                cand_centers = res.x[:2*n].reshape((n, 2))
                cand_radii = res.x[2*n:]
                cand_centers, cand_radii = _make_valid_and_scale(cand_centers, cand_radii, n)
                if _check_valid(cand_centers, cand_radii, n):
                    score = np.sum(cand_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = cand_centers
                        best_radii = cand_radii
        except Exception:
            pass

    # Final validation pass
    best_centers, best_radii = _make_valid_and_scale(best_centers, best_radii, n)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
