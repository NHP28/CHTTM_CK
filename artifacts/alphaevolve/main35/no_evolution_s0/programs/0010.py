"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink to enforce non-overlap
        for _ in range(10):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d > 1e-12:
                            overlap = min_d - d
                            dir_vec = (centers[j] - centers[i]) / d
                            centers[i] -= dir_vec * (overlap * 0.5)
                            centers[j] += dir_vec * (overlap * 0.5)
                        radii[i] *= 0.99
                        radii[j] *= 0.99
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        return centers, radii

    def get_initial_layouts():
        layouts = []
        
        # 1. Grid layout
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r * 0.9)
        layouts.append((c, rad))

        # 2. Hexagonal-ish spread with variable sizes
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radii_init = np.random.uniform(0.05, 0.15, n)
        r_dist = np.random.uniform(0.1, 0.4, n)
        c2 = np.column_stack([0.5 + r_dist * np.cos(angles), 0.5 + r_dist * np.sin(angles)])
        layouts.append((c2, radii_init))

        # 3. Corner/edge heavy layout
        c3 = []
        rad3 = []
        # corners
        for cx, cy in [(0.15, 0.15), (0.85, 0.15), (0.15, 0.85), (0.85, 0.85)]:
            c3.append([cx, cy])
            rad3.append(0.12)
        # fill rest randomly
        while len(c3) < n:
            c3.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            rad3.append(0.08)
        layouts.append((np.array(c3), np.array(rad3)))

        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts()

    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        # SLSQP optimization
        x0 = np.concatenate([init_c.flatten(), init_r])

        def objective(x):
            rs = x[2 * n:]
            return -np.sum(rs)

        def constraints_func(x):
            cs = x[:2 * n].reshape((n, 2))
            rs = x[2 * n:]
            
            cons = []
            # Containment: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
            for i in range(n):
                cons.append(cs[i, 0] - rs[i])
                cons.append(1.0 - rs[i] - cs[i, 0])
                cons.append(cs[i, 1] - rs[i])
                cons.append(1.0 - rs[i] - cs[i, 1])
                cons.append(rs[i] - 1e-4) # min radius

            # Non-overlap: dist >= r_i + r_j
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(cs[i] - cs[j])
                    cons.append(d - (rs[i] + rs[j]))

            return np.array(cons)

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-4}
            )
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = opt_x[:2 * n].reshape((n, 2))
                r_opt = opt_x[2 * n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
