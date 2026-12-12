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

    # Generate diverse initial configurations
    def get_initial_layouts(n):
        layouts = []

        # Layout 1: Grid-based with varied sizes (larger near corners/center)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    x = (2 * i + 1) * r_base
                    y = (2 * j + 1) * r_base
                    centers.append([x, y])
                    # Make corner/edge circles slightly different
                    dist_corner = min(x, 1-x) + min(y, 1-y)
                    radii.append(r_base * (0.8 + 0.4 * (1.0 - min(1.0, dist_corner))))
        layouts.append((np.array(centers), np.array(radii)))

        # Layout 2: Hexagonal-ish perturbation
        centers = []
        radii = []
        for i in range(n):
            angle = 2.0 * np.pi * i / n
            r_dist = 0.3 + 0.1 * np.sin(i)
            x = 0.5 + r_dist * np.cos(angle)
            y = 0.5 + r_dist * np.sin(angle)
            x = np.clip(x, 0.1, 0.9)
            y = np.clip(y, 0.1, 0.9)
            centers.append([x, y])
            radii.append(0.1)
        layouts.append((np.array(centers), np.array(radii)))

        # Layout 3: Random valid starting configuration with diverse radii
        np.random.seed(42)
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii = np.random.uniform(0.04, 0.12, size=(n,))
        layouts.append((centers, radii))

        return layouts

    def make_valid(centers, radii):
        # Featurize safely by pulling back radii and centers
        n = len(radii)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii to ensure no overlaps and inside bounds
        for _ in range(50):
            changed = False
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        if radii[i] + radii[j] > 0:
                            factor = d / (radii[i] + radii[j])
                            radii[i] *= max(0.1, factor * 0.99)
                            radii[j] *= max(0.1, factor * 0.99)
                            changed = True
            if not changed:
                break
        return centers, radii

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts(n)

    # Add perturbed versions of layouts for more search variety
    extra_layouts = []
    for c, r in layouts:
        np.random.seed(int(time.time() * 1000) % 2**32)
        extra_layouts.append((np.clip(c + np.random.normal(0, 0.02, c.shape), 0.05, 0.95), np.clip(r * np.random.uniform(0.8, 1.2, r.shape), 0.02, 0.2)))
    layouts.extend(extra_layouts)

    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        c_init, r_init = make_valid(c_init, r_init)
        x0 = np.hstack([c_init.flatten(), r_init])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - c[i, 0] - r[i])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - c[i, 1] - r[i])
                res.append(r[i] - 1e-4)
            return np.array(res)

        def constraint_distances(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    res.append(d - (r[i] + r[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_distances}
        ]

        # Quick SLSQP optimization with limited iterations to fit time budget
        time_left = time_budget - (time.perf_counter() - start_time)
        max_iter = max(10, int(min(200, time_left * 80)))

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints=cons,
                options={'maxiter': max_iter, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                cand_c = res.x[:2*n].reshape((n, 2))
                cand_r = res.x[2*n:]
                cand_c, cand_r = make_valid(cand_c, cand_r)
                score = np.sum(cand_r)
                if score > best_score:
                    best_score = score
                    best_centers = cand_c.copy()
                    best_radii = cand_r.copy()
        except Exception:
            continue

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r) * 0.95

    return make_valid(best_centers, best_radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
