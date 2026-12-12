"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
        # Iteratively shrink overlapping or boundary-violating circles
        for _ in range(50):
            changed = False
            # Boundaries
            for i in range(n):
                max_r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                if radii[i] > max_r:
                    radii[i] = max(1e-5, max_r)
                    changed = True
            # Overlaps
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
            violations = r_sum - dist
            np.fill_diagonal(violations, 0)
            max_viol = np.max(violations, axis=1)
            for i in range(n):
                if max_viol[i] > 0:
                    radii[i] = max(1e-5, radii[i] - max_viol[i] * 0.5)
                    changed = True
            if not changed:
                break
        return centers, radii

    # Generate candidate initial layouts
    candidates = []
    
    # 1. Regular grid with varied radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    xs = np.linspace(r_base, 1 - r_base, k)
    ys = np.linspace(r_base, 1 - r_base, k)
    xx, yy = np.meshgrid(xs, ys)
    c_grid = np.column_stack([xx.ravel()[:n], yy.ravel()[:n]])
    # Make some circles larger (e.g. corners and center)
    r_grid = np.full(n, r_base)
    candidates.append((c_grid, r_grid))

    # 2. Hexagonal-like structure
    c_hex = []
    r_hex = []
    rows = int(np.ceil(np.sqrt(n * 1.2)))
    count = 0
    for r_idx in range(rows):
        y = (r_idx + 0.5) / rows
        cols = int(np.ceil(np.sqrt(n)))
        for c_idx in range(cols):
            if count >= n:
                break
            x = (c_idx + 0.5 + (0.5 if r_idx % 2 == 1 else 0)) / (cols + 0.5)
            c_hex.append([x, y])
            r_hex.append(0.4 / rows)
            count += 1
    if len(c_hex) == n:
        candidates.append((np.array(c_hex), np.array(r_hex)))

    # 3. Random diverse sizes
    rng = np.random.default_rng(42)
    for _ in range(5):
        c_rand = rng.uniform(0.1, 0.9, size=(n, 2))
        r_rand = rng.uniform(0.02, 0.12, size=n)
        candidates.append((c_rand, r_rand))

    best_centers = None
    best_radii = None
    best_score = -1.0

    # SLSQP optimization setup
    # State vector x: [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
    
    def objective(x):
        return -np.sum(x[2*n:]) # Maximize sum of radii

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # 1. Boundary constraints:
        # r_i <= c_x <= 1 - r_i  =>  c_x - r_i >= 0,  1 - r_i - c_x >= 0
        b_cons = []
        for i in range(n):
            b_cons.append(centers[i, 0] - radii[i])
            b_cons.append(1.0 - radii[i] - centers[i, 0])
            b_cons.append(centers[i, 1] - radii[i])
            b_cons.append(1.0 - radii[i] - centers[i, 1])
            b_cons.append(radii[i]) # radius > 0

        # 2. Distance constraints: dist(i, j) >= r_i + r_j
        d_cons = []
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist = np.sqrt(dx*dx + dy*dy)
                d_cons.append(dist - (radii[i] + radii[j]))

        return np.concatenate([b_cons, d_cons])

    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        
        c_init, r_init = make_valid(c_init, r_init)
        x0 = np.concatenate([c_init.ravel(), r_init])
        
        # Bounds: centers in [0, 1], radii in [0.001, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-4, 0.5)] * n
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                x_res = res.x
                c_res = x_res[:2*n].reshape((n, 2))
                r_res = x_res[2*n:]
                c_res, r_res = make_valid(c_res, r_res)
                if is_valid(c_res, r_res):
                    score = np.sum(r_res)
                    if score > best_score:
                        best_score = score
                        best_centers = c_res
                        best_radii = r_res
        except Exception:
            continue

    # Fallback if no optimization succeeded
    if best_centers is None or not is_valid(best_centers, best_radii):
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
