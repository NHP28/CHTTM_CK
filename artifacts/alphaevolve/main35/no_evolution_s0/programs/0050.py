"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Grid-based with varied radii (larger in corners/center)
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        # Assign varying radii based on distance from center/corners
        dist_center = np.sqrt((centers[:, 0] - 0.5)**2 + (centers[:, 1] - 0.5)**2)
        radii = 0.05 + 0.08 * (dist_center / 0.7)
        radii = np.clip(radii, 0.03, 0.15)
        layouts.append((centers, radii))

        # Layout 2: Hexagonal-ish structure
        centers = []
        radii = []
        # Ring 1: Corners and edges
        corner_r = 0.09
        corners = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
        for c in corners:
            centers.append(c)
            radii.append(corner_r)
        
        # Fill remaining with smaller/medium circles
        np.random.seed(42)
        while len(centers) < n:
            c = np.random.uniform(0.15, 0.85, 2)
            r = np.random.uniform(0.04, 0.08)
            centers.append(c)
            radii.append(r)
        layouts.append((np.array(centers), np.array(radii)))

        # Layout 3: Pure random diverse sizes
        np.random.seed(1337)
        centers = np.random.uniform(0.1, 0.9, (n, 2))
        radii = np.random.uniform(0.04, 0.1, n)
        layouts.append((centers, radii))

        return layouts

    def make_valid(centers, radii):
        # Clip to box
        radii = np.clip(radii, 0.01, 0.4)
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
        
        # Fix overlaps and bound violations iteratively
        for _ in range(50):
            changed = False
            for i in range(n):
                r_max_box = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                if radii[i] > r_max_box:
                    radii[i] = max(0.01, r_max_box)
                    changed = True
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-8:
                            d = 1e-8
                            centers[j] += 1e-5
                        excess = min_d - d
                        # shrink both slightly
                        radii[i] = max(0.01, radii[i] - excess * 0.5)
                        radii[j] = max(0.01, radii[j] - excess * 0.5)
                        changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)

    for centers_init, radii_init0 in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        # Pack variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers_init.ravel(), radii_init0])

        def objective(x):
            rs = x[2*n:]
            return -np.sum(rs)

        def constraint_bounds(x):
            # r_i <= x_i <= 1 - r_i and r_i <= y_i <= 1 - r_i
            # equivalently: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
            res = []
            for i in range(n):
                xi, yi, ri = x[2*i], x[2*i+1], x[2*n+i]
                res.append(xi - ri)
                res.append(1 - xi - ri)
                res.append(yi - ri)
                res.append(1 - yi - ri)
                res.append(ri - 0.005) # minimum radius
            return np.array(res)

        def constraint_overlap(x):
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    xi, yi, ri = x[2*i], x[2*i+1], x[2*n+i]
                    xj, yj, rj = x[2*j], x[2*j+1], x[2*n+j]
                    dist_sq = (xi - xj)**2 + (yi - yj)**2
                    res.append(dist_sq - (ri + rj)**2)
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.005, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 200, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cand_x = res.x[:2*n].reshape(n, 2)
                cand_r = res.x[2*n:]
                cand_x, cand_r = make_valid(cand_x, cand_r)
                score = np.sum(cand_r)
                if score > best_score:
                    best_score = score
                    best_centers = cand_x.copy()
                    best_radii = cand_r.copy()
        except Exception:
            continue

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final strict validity enforcement
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
