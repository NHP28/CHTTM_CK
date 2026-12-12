"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_valid_packing(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(30):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d > 1e-12:
                            overlap = 0.5 * (min_d - d)
                            dir_vec = (centers[j] - centers[i]) / d
                            centers[i] -= dir_vec * overlap
                            centers[j] += dir_vec * overlap
                        else:
                            centers[i] += np.array([0.001, 0.001])
                        changed = True
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not changed:
                break
        
        for _ in range(50):
            max_r = np.min([
                centers[:, 0], 1.0 - centers[:, 0],
                centers[:, 1], 1.0 - centers[:, 1]
            ], axis=0)
            radii = np.minimum(radii, max_r)
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if sum_r > d:
                        factor = d / sum_r
                        radii[i] *= factor
                        radii[j] *= factor
            radii = np.maximum(radii, 1e-5)
            
        return centers, radii

    def generate_initial_layout(layout_id):
        centers = np.zeros((n, 2))
        radii = np.zeros(n)
        
        if layout_id == 0:
            # Hexagonal-like / perturbed grid with varying sizes
            k = int(np.ceil(np.sqrt(n)))
            idx = 0
            for i in range(k):
                for j in range(k):
                    if idx < n:
                        x = (i + 0.5) / k + 0.02 * np.sin(idx)
                        y = (j + 0.5) / k + 0.02 * np.cos(idx)
                        centers[idx] = [x, y]
                        # Mix of sizes
                        radii[idx] = 0.05 + 0.04 * ((idx % 3) + 1)
                        idx += 1
        elif layout_id == 1:
            # Concentric rings + center
            centers[0] = [0.5, 0.5]
            radii[0] = 0.12
            idx = 1
            rings = [
                (6, 0.25, 0.08),
                (10, 0.42, 0.07),
                (n - 17, 0.48, 0.05)
            ]
            for count, r_dist, r_sz in rings:
                for i in range(max(0, count)):
                    if idx < n:
                        angle = 2 * np.pi * i / max(1, count)
                        centers[idx] = [0.5 + r_dist * np.cos(angle), 0.5 + r_dist * np.sin(angle)]
                        radii[idx] = r_sz
                        idx += 1
            while idx < n:
                centers[idx] = np.random.uniform(0.1, 0.9, 2)
                radii[idx] = 0.04
                idx += 1
        elif layout_id == 2:
            # Corners and edges heavy, center light
            corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
            for i in range(min(4, n)):
                centers[i] = corners[i]
                radii[i] = 0.13
            idx = 4
            while idx < n:
                centers[idx] = np.random.uniform(0.1, 0.9, 2)
                radii[idx] = np.random.uniform(0.03, 0.08)
                idx += 1
        else:
            np.random.seed(layout_id)
            centers = np.random.uniform(0.15, 0.85, (n, 2))
            radii = np.random.uniform(0.04, 0.1, n)

        return get_valid_packing(centers, radii)

    best_centers = None
    best_radii = None
    best_score = -1.0

    layout_id = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        centers_init, radii_init = generate_initial_layout(layout_id)
        layout_id += 1

        x0 = np.hstack([centers_init.flatten(), radii_init])

        def objective(x):
            return -np.sum(x[2*n:])

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        def make_bound_constraint(i, axis, lower=True):
            if lower:
                return lambda x: x[i] - x[2*n + i]
            else:
                return lambda x: 1.0 - x[i] - x[2*n + i]

        def make_bound_grad(i, axis, lower=True):
            g = np.zeros(3*n)
            g[i] = 1.0 if lower else -1.0
            g[2*n + i] = -1.0
            return lambda x: g

        for i in range(n):
            for axis in [0, 1]:
                idx = 2*i + axis
                constraints.append({'type': 'ineq', 'fun': make_bound_constraint(idx, axis, True), 'jac': make_bound_grad(idx, axis, True)})
                constraints.append({'type': 'ineq', 'fun': make_bound_constraint(idx, axis, False), 'jac': make_bound_grad(idx, axis, False)})

        # Distance constraints between circles: dist(i, j) >= r_i + r_j => dist^2 >= (r_i + r_j)^2
        def make_dist_constraint(i, j):
            def fun(x):
                c_i = x[2*i:2*i+2]
                c_j = x[2*j:2*j+2]
                d2 = np.sum((c_i - c_j)**2)
                r_sum = x[2*n + i] + x[2*n + j]
                return d2 - r_sum**2
            return fun

        def make_dist_grad(i, j):
            def jac(x):
                g = np.zeros(3*n)
                c_i = x[2*i:2*i+2]
                c_j = x[2*j:2*j+2]
                diff = c_i - c_j
                r_sum = x[2*n + i] + x[2*n + j]
                
                g[2*i:2*i+2] = 2.0 * diff
                g[2*j:2*j+2] = -2.0 * diff
                g[2*n + i] = -2.0 * r_sum
                g[2*n + j] = -2.0 * r_sum
                return g
            return jac

        for i in range(n):
            for j in range(i + 1, n):
                constraints.append({
                    'type': 'ineq',
                    'fun': make_dist_constraint(i, j),
                    'jac': make_dist_grad(i, j)
                })

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        for i in range(n):
            bounds.append((1e-5, 0.5))

        try:
            res = minimize(objective, x0, jac=obj_grad, constraints=constraints, bounds=bounds,
                           method='SLSQP', options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = get_valid_packing(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt.copy()
                    best_radii = r_opt.copy()
        except Exception:
            pass

    if best_centers is None:
        # Fallback
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
