"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def is_valid(centers, radii):
        tol = 1e-9
        if np.any(radii <= 0):
            return False
        if np.any(centers < radii - tol) or np.any(centers > 1 - radii + tol):
            return False
        dist = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        req = radii[:, None] + radii[None, :]
        if np.any(dist < req - tol):
            return False
        return True

    def make_valid(centers, radii):
        # Clip to boundaries
        radii = np.maximum(radii, 1e-5)
        radii = np.minimum(radii, 0.5)
        for _ in range(10):
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            dist = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
            np.fill_diagonal(dist, np.inf)
            sum_r = radii[:, None] + radii[None, :]
            violation = sum_r - dist
            max_viol = np.max(violation)
            if max_viol <= 1e-9:
                break
            # Shrink violating pairs
            idx1, idx2 = np.where(violation > 0)
            for i, j in zip(idx1, idx2):
                if i < j:
                    overlap = violation[i, j]
                    radii[i] -= overlap * 0.55
                    radii[j] -= overlap * 0.55
            radii = np.maximum(radii, 1e-5)
        return centers, radii

    def get_initial_layouts():
        layouts = []
        # 1. Grid layout with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r_grid = 0.5 / k
        c_grid = np.array([[(2 * i + 1) * r_grid, (2 * j + 1) * r_grid] for i in range(k) for j in range(k)][:n])
        rad_grid = np.full(n, r_grid * 0.95)
        layouts.append((c_grid, rad_grid))

        # 2. Hexagonal / staggered layout
        c_hex = []
        y = r_grid
        row = 0
        while len(c_hex) < n:
            x_offset = r_grid if row % 2 == 0 else 2 * r_grid
            x = x_offset
            while x < 1.0 and len(c_hex) < n:
                c_hex.append([x, y])
                x += 2 * r_grid
            y += r_grid * np.sqrt(3)
            row += 1
        c_hex = np.array(c_hex[:n])
        rad_hex = np.full(n, r_grid * 0.9)
        layouts.append((c_hex, rad_hex))

        # 3. Size hierarchy layout: some large circles, some small
        np.random.seed(42)
        c_rand = np.random.uniform(0.2, 0.8, size=(n, 2))
        rad_rand = np.random.uniform(0.03, 0.12, size=n)
        layouts.append((c_rand, rad_rand))

        # 4. Corner & Edge favored layout
        c_ce = np.zeros((n, 2))
        rad_ce = np.zeros(n)
        for i in range(n):
            if i == 0:
                c_ce[i] = [0.15, 0.15]; rad_ce[i] = 0.14
            elif i == 1:
                c_ce[i] = [0.85, 0.15]; rad_ce[i] = 0.14
            elif i == 2:
                c_ce[i] = [0.15, 0.85]; rad_ce[i] = 0.14
            elif i == 3:
                c_ce[i] = [0.85, 0.85]; rad_ce[i] = 0.14
            else:
                c_ce[i] = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
                rad_ce[i] = np.random.uniform(0.04, 0.08)
        layouts.append((c_ce, rad_ce))

        return layouts

    layouts = get_initial_layouts()

    # Time management
    time_per_run = min(1.5, time_budget / max(1, len(layouts)))

    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget - 0.2:
            break

        c_init, r_init = make_valid(c_init, r_init)
        x0 = np.hstack([c_init.flatten(), r_init])

        def objective(x):
            return -np.sum(x[2 * n:])

        def constraint_bounds(x):
            c = x[:2 * n].reshape(n, 2)
            r = x[2 * n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1 - r[i] - c[i, 0])
                res.append(c[i, 1] - r[i])
                res.append(1 - r[i] - c[i, 1])
                res.append(r[i] - 1e-5)
            return np.array(res)

        def constraint_dist(x):
            c = x[:2 * n].reshape(n, 2)
            r = x[2 * n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    res.append(d - (r[i] + r[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_dist}
        ]

        bounds = []
        for i in range(n):
            bounds.extend([(0.0, 1.0), (0.0, 1.0)])
        for i in range(n):
            bounds.append((1e-5, 0.5))

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2 * n].reshape(n, 2)
                r_opt = res.x[2 * n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

    # Fallback if needed
    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.95
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
