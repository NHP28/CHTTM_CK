"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        # Enforce bounds
        for i in range(n):
            radii[i] = max(radii[i], 1e-6)
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        
        # Iteratively push apart overlapping circles and adjust to boundary
        for _ in range(50):
            changed = False
            for i in range(n):
                r_i = radii[i]
                x_i, y_i = centers[i]
                # Boundary constraints
                if x_i < r_i: x_i = r_i; changed = True
                if x_i > 1 - r_i: x_i = 1 - r_i; changed = True
                if y_i < r_i: y_i = r_i; changed = True
                if y_i > 1 - r_i: y_i = 1 - r_i; changed = True
                centers[i] = (x_i, y_i)

            for i in range(n):
                for j in range(i + 1, n):
                    dx = centers[j, 0] - centers[j, 0] # wait, fix index
                    pass

        # Robust relaxation for overlaps and boundary
        for _ in range(100):
            for i in range(n):
                radii[i] = max(radii[i], 1e-6)
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            
            # shrink radii slightly to be safe
            for i in range(n):
                r_i = radii[i]
                x_i, y_i = centers[i]
                radii[i] = min(radii[i], x_i, 1 - x_i, y_i, 1 - y_i)

            overlap = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        overlap = True
                        if d > 1e-8:
                            excess = (min_d - d) / 2.0
                            direction = (centers[j] - centers[i]) / d
                            centers[i] -= direction * excess
                            centers[j] += direction * excess
                        else:
                            centers[j] += np.array([0.001, 0.001])
            if not overlap:
                break
        
        # Final shrink to guarantee strict validity
        for i in range(n):
            r_i = radii[i]
            x_i, y_i = centers[i]
            radii[i] = min(radii[i], x_i, 1 - x_i, y_i, 1 - y_i)
            for j in range(n):
                if i != j:
                    d = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                    if d < radii[i] + radii[j]:
                        radii[i] = max(1e-5, d - radii[j] - 1e-8)

        return centers, radii

    def get_initial_layouts():
        layouts = []
        
        # Layout 1: Perturbed grid with varied sizes (larger near corners/edges)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) >= n:
                    break
                x = (i + 0.5) / k
                y = (j + 0.5) / k
                centers.append([x, y])
                # Distize sizes based on distance to center
                dist_center = np.hypot(x - 0.5, y - 0.5)
                radii.append(r_base * (0.8 + 0.5 * dist_center))
        layouts.append((np.array(centers), np.array(radii)))

        # Layout 2: Hexagonal-like staggered rows
        centers = []
        radii = []
        row = 0
        y = 0.1
        while len(centers) < n:
            x_offset = 0.05 if row % 2 == 1 else 0.1
            x = x_offset
            while x < 0.95 and len(centers) < n:
                centers.append([x, y])
                dist_edge = min(x, 1-x, y, 1-y)
                radii.append(max(0.02, 0.05 + 0.05 * dist_edge))
                x += 0.18
            y += 0.16
            row += 1
        if len(centers) < n:
            while len(centers) < n:
                centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
                radii.append(0.03)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # Layout 3: Random valid-ish
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.full(n, 0.04)
        layouts.append((centers, radii))

        return layouts

    best_score = -1
    best_packing = None

    layouts = get_initial_layouts()

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - r[i] - c[i, 0])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - r[i] - c[i, 1])
                res.append(r[i] - 1e-5)
            return np.array(res)

        def constraint_overlap(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.hypot(c[i, 0] - c[j, 0], c[i, 1] - c[j, 1])
                    res.append(d - (r[i] + r[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons, options={'maxiter': 100, 'ftol': 1e-5})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape(n, 2)
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
