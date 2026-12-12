"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(50):
            changed = False
            for i in range(n):
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        if d < 1e-12:
                            # Perturb slightly
                            centers[j] += np.random.uniform(-1e-4, 1e-4, 2)
                            d = np.linalg.norm(centers[i] - centers[j])
                        factor = d / s
                        # Scale down radii slightly to meet distance constraint
                        radii[i] *= factor * 0.999
                        radii[j] *= factor * 0.999
                        changed = True
            if not changed:
                break
        return centers, radii

    def get_initial_layouts(n):
        layouts = []

        # Layout 1: Perturbed grid with varying sizes
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers1 = []
        radii1 = []
        for i in range(k):
            for j in range(k):
                if len(centers1) < n:
                    x = (2 * i + 1) * r_base
                    y = (2 * j + 1) * r_base
                    centers1.append([x, y])
                    # Make corners and edges slightly larger or mixed
                    if (i == 0 or i == k-1) and (j == 0 or j == k-1):
                        radii1.append(r_base * 1.2)
                    else:
                        radii1.append(r_base * 0.9)
        layouts.append((np.array(centers1), np.array(radii1)))

        # Layout 2: Hexagonal-ish packing
        centers2 = []
        radii2 = []
        rows = int(np.ceil(np.sqrt(n)))
        r2 = 0.45 / rows
        idx = 0
        for row in range(rows):
            cols = rows if row % 2 == 0 else rows - 1
            y = (row + 0.5) * (1.0 / rows)
            for col in range(cols):
                if idx >= n:
                    break
                x = (col + (0.5 if row % 2 != 0 else 0.0) + 0.5) * (1.0 / rows)
                centers2.append([x, y])
                radii2.append(r2 * np.random.uniform(0.8, 1.2))
                idx += 1
        if len(centers2) < n:
            for _ in range(n - len(centers2)):
                centers2.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
                radii2.append(r2 * 0.8)
        layouts.append((np.array(centers2[:n]), np.array(radii2[:n])))

        # Layout 3: Random valid packing
        centers3 = np.random.uniform(0.2, 0.8, (n, 2))
        radii3 = np.full(n, 0.05)
        layouts.append((centers3, radii3))

        return layouts

    def objective(x):
        # x is [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def constraint_bounds(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        # r_i <= x_i <= 1 - r_i and r_i <= y_i <= 1 - r_i
        # which means: r_i - x_i <= 0, x_i + r_i - 1 <= 0, etc.
        res = []
        for i in range(n):
            xi, yi = centers[i]
            ri = radii[i]
            res.append(xi - ri)
            res.append(1.0 - xi - ri)
            res.append(yi - ri)
            res.append(1.0 - yi - ri)
            res.append(ri - 1e-5) # radius > 0
        return np.array(res)

    def constraint_distances(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                res.append(d - (radii[i] + radii[j]))
        return np.array(res)

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts(n)

    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        # Make initial layout strictly valid
        init_c, init_r = make_valid(init_c.copy(), init_r.copy())
        x0 = np.concatenate([init_c.flatten(), init_r])

        constraints = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_distances}
        ]

        try:
            # Short SLSQP optimization
            res = minimize(objective, x0, method='SLSQP', constraints=constraints,
                           options={'maxiter': 100, 'ftol': 1e-4})
            if res.success or res.fun < 0:
                xf = res.x
                c_opt = xf[:2*n].reshape((n, 2))
                r_opt = xf[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

        # Also evaluate the raw valid layout
        score_init = np.sum(init_r)
        if score_init > best_score:
            best_score = score_init
            best_centers = init_c
            best_radii = init_r

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
