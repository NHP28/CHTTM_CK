"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_valid_packing(centers, radii):
        # Ensure inside bounds
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = max(radii[i], 1e-5)
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
        
        # Shrink/adjust to remove overlaps
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-8:
                            factor = 0.9
                        else:
                            factor = min_d / d
                        # Adjust radii
                        total_r = radii[i] + radii[j]
                        if total_r > 0:
                            radii[i] *= 0.99 * min_d / total_r
                            radii[j] *= 0.99 * min_d / total_r
                        changed = True
            # Check bounds again
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                radii[i] = max(radii[i], 1e-6)
            if not changed:
                break
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # Layout 1: Grid with variable radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r * 0.9)
        # Make corner/edge circles slightly larger or smaller
        for i in range(n):
            if c[i, 0] < 0.2 or c[i, 0] > 0.8 or c[i, 1] < 0.2 or c[i, 1] > 0.8:
                rad[i] *= 0.9
        layouts.append((c, rad))

        # Layout 2: Hexagonal-ish perturbation
        c2 = c.copy()
        for i in range(n):
            if i % 2 == 1:
                c2[i, 0] += r * 0.5
        rad2 = np.full(n, r * 0.85)
        layouts.append((c2, rad2))

        # Layout 3: Random centers with small radii
        np.random.seed(42)
        c3 = np.random.uniform(0.2, 0.8, size=(n, 2))
        rad3 = np.full(n, 0.05)
        layouts.append((c3, rad3))

        # Layout 4: Concentric / Ring-like + corners
        c4 = []
        # 4 corners
        c4.append([0.15, 0.15])
        c4.append([0.15, 0.85])
        c4.append([0.85, 0.15])
        c4.append([0.85, 0.85])
        # 4 edges
        c4.append([0.5, 0.1])
        c4.append([0.5, 0.9])
        c4.append([0.1, 0.5])
        c4.append([0.9, 0.5])
        # Rest in middle
        while len(c4) < n:
            c4.append([np.random.uniform(0.25, 0.75), np.random.uniform(0.25, 0.75)])
        c4 = np.array(c4[:n])
        rad4 = np.full(n, 0.08)
        layouts.append((c4, rad4))

        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = generate_initial_layouts()

    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        # Flatten x, y, r
        x0 = np.zeros(3 * n)
        x0[:2*n] = init_c.flatten()
        x0[2*n:] = init_r

        def objective(x):
            # Maximize sum of radii -> minimize negative sum
            return -np.sum(x[2*n:])

        def obj_grad(x):
            grad = np.zeros(3 * n)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        # 1. Box constraints: r <= x <= 1-r, r <= y <= 1-r, r > 0
        # Implemented via bounds
        bounds = []
        for i in range(n):
            bounds.append((1e-5, 0.5)) # x bounds placeholder, updated dynamically or handled via constraints
        # Actually SLSQP bounds work well if fixed, but box constraints depend on r.
        # Better to put them as non-linear constraints or fixed box bounds with conservative r bounds.
        
        # Let's use explicit constraints for safety and flexibility
        cons = []
        
        # Box constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0, r_i >= 1e-5
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i],
                                       'jac': lambda x, i=i: np.array([1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i],
                                       'jac': lambda x, i=i: np.array([-1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i],
                                       'jac': lambda x, i=i: np.array([1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i],
                                       'jac': lambda x, i=i: np.array([-1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # r_i >= 1e-5
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-5,
                                       'jac': lambda x, i=i: np.array([1.0 if k == 2*n + i else 0.0 for k in range(3*n)])})

        # Non-overlap constraints: dist(i, j) >= r_i + r_j => dist^2 >= (r_i + r_j)^2
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_constraint(i, j):
                    def fun(x):
                        dx = x[i] - x[j]
                        dy = x[n + i] - x[n + j]
                        dist_sq = dx*dx + dy*dy
                        min_dist = x[2*n + i] + x[2*n + j]
                        return dist_sq - min_dist * min_dist
                    def jac(x):
                        g = np.zeros(3 * n)
                        dx = x[i] - x[j]
                        dy = x[n + i] - x[n + j]
                        min_dist = x[2*n + i] + x[2*n + j]
                        g[i] = 2 * dx
                        g[j] = -2 * dx
                        g[n + i] = 2 * dy
                        g[n + j] = -2 * dy
                        g[2*n + i] = -2 * min_dist
                        g[2*n + j] = -2 * min_dist
                        return g
                    return {'type': 'ineq', 'fun': fun, 'jac': jac}
                cons.append(make_overlap_constraint(i, j))

        # Set initial bounds for variables to prevent optimizer going wild
        var_bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            time_left = time_budget - (time.perf_counter() - start_time)
            max_iter = max(10, int(time_left * 20))
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=cons, bounds=var_bounds,
                           options={'maxiter': max_iter, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape(n, 2)
                r_opt = opt_x[2*n:]
                c_opt, r_opt = get_valid_packing(c_opt, r_opt)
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

    return get_valid_packing(best_centers, best_radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
