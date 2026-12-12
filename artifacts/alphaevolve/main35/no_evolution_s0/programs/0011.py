"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        if np.any(centers - radii < -1e-9) or np.any(centers + radii > 1 + 1e-9):
            return False
        dists = np.sqrt(np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=-1))
        np.fill_diagonal(dists, np.inf)
        req = radii[:, None] + radii[None, :] - 1e-9
        if np.any(dists < req):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Iteratively push apart overlapping circles and boundaries
        for _ in range(50):
            changed = False
            # Boundaries
            for i in range(n):
                r = radii[i]
                for c in (0, 1):
                    if centers[i, c] - r < 0:
                        centers[i, c] = r
                        changed = True
                    if centers[i, c] + r > 1:
                        centers[i, c] = 1 - r
                        changed = True
            # Overlaps
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        if dist < 1e-8:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = diff / dist
                        push = (min_dist - dist) / 2.0
                        centers[i] += dir_vec * push
                        centers[j] -= dir_vec * push
                        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
                        changed = True
            if not changed:
                break
        # Final shrink to guarantee strict validity
        for _ in range(20):
            valid = True
            for i in range(n):
                if centers[i, 0] - radii[i] < 0 or centers[i, 0] + radii[i] > 1 or \
                   centers[i, 1] - radii[i] < 0 or centers[i, 1] + radii[i] > 1:
                    valid = False
            for i in range(n):
                for j in range(i + 1, n):
                    if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j]:
                        valid = False
            if valid:
                break
            radii *= 0.99
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Generate initial candidates
    candidates = []

    # 1. Uniform grid
    k = int(np.ceil(np.sqrt(n)))
    r_uni = 0.45 / k
    c_uni = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    rad_uni = np.full(n, r_uni)
    candidates.append((c_uni, rad_uni))

    # 2. Perturbed grids and varied sizes
    np.random.seed(42)
    for _ in range(5):
        c = c_uni + np.random.uniform(-0.02, 0.02, (n, 2))
        rad = np.full(n, r_uni) * np.random.uniform(0.8, 1.2, n)
        c, rad = make_valid(c, rad)
        candidates.append((c, rad))

    # 3. Random valid-ish initializations
    for seed_val in range(10):
        np.random.seed(seed_val)
        c = np.random.uniform(0.1, 0.9, (n, 2))
        rad = np.random.uniform(0.03, 0.1, n)
        c, rad = make_valid(c, rad)
        candidates.append((c, rad))

    best_centers = c_uni
    best_radii = rad_uni
    best_score = np.sum(rad_uni)

    # Optimization setup
    def objective(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def obj_grad(x):
        grad = np.zeros(3*n)
        grad[2*n:] = -1.0
        return grad

    def get_constraints(n):
        cons = []
        # Box constraints and radii > 0 are handled by bounds
        # Boundary constraints: r_i <= x_i <= 1 - r_i  =>  x_i - r_i >= 0 and 1 - x_i - r_i >= 0
        for i in range(n):
            def make_bound_constr_min_x(i):
                return lambda x: x[2*i] - x[2*n + i]
            def make_bound_constr_max_x(i):
                return lambda x: 1.0 - x[2*i] - x[2*n + i]
            def make_bound_constr_min_y(i):
                return lambda x: x[2*i+1] - x[2*n + i]
            def make_bound_constr_max_y(i):
                return lambda x: 1.0 - x[2*i+1] - x[2*n + i]
            
            cons.append({'type': 'ineq', 'fun': make_bound_constr_min_x(i)})
            cons.append({'type': 'ineq', 'fun': make_bound_constr_max_x(i)})
            cons.append({'type': 'ineq', 'fun': make_bound_constr_min_y(i)})
            cons.append({'type': 'ineq', 'fun': make_bound_constr_max_y(i)})

        # Distance constraints between pairs
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_constr(i, j):
                    return lambda x: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n + i] + x[2*n + j])
                cons.append({'type': 'ineq', 'fun': make_dist_constr(i, j)})
        return cons

    constraints = get_constraints(n)
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.5)] * n

    for c, rad in candidates:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
        
        x0 = np.concatenate([c.flatten(), rad])
        
        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=constraints, bounds=bounds,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.status in [3, 4]:  # 3 or 4 can be maxiter reached but still useful
                opt_c = res.x[:2*n].reshape(n, 2)
                opt_rad = res.x[2*n:]
                opt_c, opt_rad = make_valid(opt_c, opt_rad)
                score = np.sum(opt_rad)
                if score > best_score and is_valid(opt_c, opt_rad):
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_rad
        except Exception:
            continue

    # Final safety check and validity guarantee
    best_centers, best_radii = make_valid(best_centers, best_radii)
    if not is_valid(best_centers, best_radii):
        best_centers, best_radii = make_valid(c_uni, rad_uni)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
