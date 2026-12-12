"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def _validate(centers, radii, n):
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    # Check boundaries
    if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
        return False
    if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
        return False
    # Check overlaps
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
            if dist + 1e-9 < radii[i] + radii[j]:
                return False
    return True

def _make_feasible(centers, radii, n):
    # Scale radii down and clamp centers so it is strictly feasible
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    # Iterative shrinkage if overlaps occur
    for _ in range(15):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                req = radii[i] + radii[j]
                if dist < req:
                    if dist > 1e-12:
                        factor = dist / req * 0.999
                        radii[i] *= factor
                        radii[j] *= factor
                    else:
                        radii[i] *= 0.95
                        radii[j] *= 0.95
                    changed = True
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        if not changed:
            break
    return centers, radii

def _generate_initial_candidates(n):
    candidates = []
    
    # 1. Grid based with varied radii
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n], dtype=float)
    radii = np.full(n, r * 0.9, dtype=float)
    # Make some circles larger (e.g. center or corners)
    for i in range(n):
        if i % 3 == 0:
            radii[i] *= 1.2
        elif i % 3 == 1:
            radii[i] *= 0.8
    candidates.append(_make_feasible(centers, radii, n))

    # 2. Hexagonal / staggered rows
    centers_list = []
    y = 0.05
    row = 0
    while len(centers_list) < n:
        x_offset = 0.05 if row % 2 == 0 else 0.1
        x = x_offset
        while x < 0.95 and len(centers_list) < n:
            centers_list.append([x, y])
            x += 0.18
        y += 0.16
        row += 1
    if len(centers_list) == n:
        c = np.array(centers_list, dtype=float)
        rad = np.full(n, 0.07, dtype=float)
        candidates.append(_make_feasible(c, rad, n))

    # 3. Random valid layouts
    np.random.seed(42)
    for _ in range(5):
        rad = np.random.uniform(0.03, 0.09, size=n)
        c = np.random.uniform(0.1, 0.9, size=(n, 2))
        candidates.append(_make_feasible(c, rad, n))

    return candidates

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    candidates = _generate_initial_candidates(n)
    
    best_centers = None
    best_radii = None
    best_score = -1.0

    # Fallback default
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    best_centers = np.array([[(2 * i + 1) * r + 0.05, (2 * j + 1) * r + 0.05] for i in range(k) for j in range(k)][:n], dtype=float)
    best_radii = np.full(n, r, dtype=float)
    best_centers, best_radii = _make_feasible(best_centers, best_radii, n)
    best_score = np.sum(best_radii)

    for centers, radii in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([centers.flatten(), radii])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def obj(x):
            return -np.sum(x[2*n:])

        # Constraints
        cons = []
        
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})       # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]}) # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})   # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]}) # 1 - y_i - r_i >= 0

        # Distance constraints between pairs
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            cons.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: np.hypot(x[i] - x[j], x[n + i] - x[n + j]) - (x[2*n + i] + x[2*n + j])
            })

        # Bounds: radii >= 1e-4, coords in [0, 1]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                obj, x0, method='SLSQP', constraints=cons, bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-5}
            )
            if res.success or res.fun < -best_score:
                opt_centers = res.x[:2*n].reshape(n, 2)
                opt_radii = res.x[2*n:]
                opt_centers, opt_radii = _make_feasible(opt_centers, opt_radii, n)
                score = np.sum(opt_radii)
                if score > best_score and _validate(opt_centers, opt_radii, n):
                    best_score = score
                    best_centers = opt_centers
                    best_radii = opt_radii
        except Exception:
            continue

    # Final polish / safety check
    best_centers, best_radii = _make_feasible(best_centers, best_radii, n)
    if not _validate(best_centers, best_radii, n):
        # Fallback to simple valid grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * r + 0.05, (2 * j + 1) * r + 0.05] for i in range(k) for j in range(k)][:n], dtype=float)
        best_radii = np.full(n, r, dtype=float)
        best_centers, best_radii = _make_feasible(best_centers, best_radii, n)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
