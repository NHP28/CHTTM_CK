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
    best_packing = None
    best_score = -1.0

    def make_valid(centers, radii):
        # Ensure inside box
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii slightly if needed to avoid overlap
        n_c = len(centers)
        for _ in range(5):
            changed = False
            for i in range(n_c):
                # Box constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(i + 1, n_c):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        if d > 1e-12:
                            factor = d / s
                            radii[i] *= factor * 0.999
                            radii[j] *= factor * 0.999
                        else:
                            radii[i] *= 0.9
                            radii[j] *= 0.9
                        changed = True
            radii = np.maximum(radii, 1e-6)
            if not changed:
                break
        return centers, radii

    def objective(x):
        # x contains [c_0_x, c_0_y, r_0, c_1_x, c_1_y, r_1, ...]
        # We want to maximize sum of radii, so minimize -sum(radii)
        return -np.sum(x[2::3])

    def objective_grad(x):
        grad = np.zeros_like(x)
        grad[2::3] = -1.0
        return grad

    def get_constraints(n_c):
        cons = []
        # Containment constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n_c):
            idx_x = 3 * i
            idx_y = 3 * i + 1
            idx_r = 3 * i + 2
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[3*i] - x[3*i+2]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[3*i] - x[3*i+2]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[3*i+1] - x[3*i+2]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[3*i+1] - x[3*i+2]})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n_c):
            for j in range(i + 1, n_c):
                def non_overlap(x, i=i, j=j):
                    dx = x[3*i] - x[3*j]
                    dy = x[3*i+1] - x[3*j+1]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-16)
                    return dist - (x[3*i+2] + x[3*j+2])
                cons.append({'type': 'ineq', 'fun': non_overlap})
        return cons

    def generate_initial_layouts(n):
        layouts = []
        # 1. Grid layout
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r * 0.8)
        layouts.append((c, rad))

        # 2. Hex-like / varied radii layout
        np.random.seed(42)
        c = np.random.uniform(0.2, 0.8, size=(n, 2))
        rad = np.random.uniform(0.03, 0.08, size=(n,))
        layouts.append((c, rad))

        # 3. Corner/edge biased layout
        c_list = []
        rad_list = []
        # corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for pt in corners[:min(n, 4)]:
            c_list.append(pt)
            rad_list.append(0.12)
        while len(c_list) < n:
            c_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            rad_list.append(0.04)
        layouts.append((np.array(c_list), np.array(rad_list)))

        # 4. Concentric ring
        c_list = [[0.5, 0.5]]
        rad_list = [0.15]
        for i in range(1, n):
            angle = 2 * np.pi * i / (n - 1)
            dist = 0.32
            c_list.append([0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)])
            rad_list.append(0.07)
        layouts.append((np.array(c_list), np.array(rad_list)))

        return layouts

    layouts = generate_initial_layouts(n)
    cons = get_constraints(n)

    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        x0 = np.empty(3 * n)
        for i in range(n):
            x0[3*i] = c_init[i, 0]
            x0[3*i+1] = c_init[i, 1]
            x0[3*i+2] = max(r_init[i], 0.01)

        # Bounds: x, y in [0, 1], r in [0, 0.5]
        bounds = []
        for i in range(n):
            bounds.extend([(0.0, 1.0), (0.0, 1.0), (0.001, 0.5)])

        try:
            res = minimize(objective, x0, method='SLSQP', jac=objective_grad, constraints=cons, bounds=bounds,
                           options={'maxiter': 200, 'ftol': 1e-4})
            if res.success or res.fun < 0:
                x_opt = res.x
                c_opt = np.column_stack((x_opt[0::3], x_opt[1::3]))
                r_opt = x_opt[2::3]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        centers = np.array([[(2 * i + 1) * (0.5/k), (2 * j + 1) * (0.5/k)] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
