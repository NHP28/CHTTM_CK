"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def is_valid(c, r):
        tol = 1e-9
        if np.any(r <= 0) or np.any(~np.isfinite(c)) or np.any(~np.isfinite(r)):
            return False
        if np.any(c[:, 0] - r < -tol) or np.any(c[:, 0] + r > 1 + tol):
            return False
        if np.any(c[:, 1] - r < -tol) or np.any(c[:, 1] + r > 1 + tol):
            return False
        n_curr = len(r)
        for i in range(n_curr):
            for j in range(i + 1, n_curr):
                dist = np.linalg.norm(c[i] - c[j])
                if dist < (r[i] + r[j] - tol):
                    return False
        return True

    def make_valid(c, r):
        c = np.clip(c, r[:, None], 1.0 - r[:, None])
        tol = 1e-9
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    min_d = r[i] + r[j]
                    if dist < min_d:
                        changed = True
                        if dist < 1e-12:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (c[j] - c[i]) / dist
                        excess = min_d - dist
                        # shrink radii slightly proportionally
                        r[i] = max(1e-4, r[i] - excess * 0.5)
                        r[j] = max(1e-4, r[j] - excess * 0.5)
            c = np.clip(c, r[:, None], 1.0 - r[:, None])
            if not changed:
                break
        # Final strict shrink
        for _ in range(20):
            ok = True
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    if dist < r[i] + r[j]:
                        ok = False
                        overlap = (r[i] + r[j] - dist) * 0.51
                        r[i] = max(1e-5, r[i] - overlap)
                        r[j] = max(1e-5, r[j] - overlap)
            c = np.clip(c, r[:, None], 1.0 - r[:, None])
            if ok:
                break
        return c, r

    def get_initial_candidates():
        cands = []
        
        # 1. Hexagonal/grid variations with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        x = np.linspace(r_base, 1 - r_base, k)
        y = np.linspace(r_base, 1 - r_base, k)
        xx, yy = np.meshgrid(x, y)
        pts = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        if len(pts) < n:
            pts = np.vstack([pts, np.random.rand(n - len(pts), 2) * 0.8 + 0.1])
        rads = np.full(n, r_base)
        # Make some corners/edges larger
        for i in range(n):
            if (pts[i, 0] < 0.2 or pts[i, 0] > 0.8) and (pts[i, 1] < 0.2 or pts[i, 1] > 0.8):
                rads[i] *= 1.4
        cands.append((pts, rads))

        # 2. Concentric ring-like layout
        centers = []
        radii = []
        # Center circle
        centers.append([0.5, 0.5])
        radii.append(0.18)
        # Ring 1
        num_r1 = min(6, n - len(centers))
        for i in range(num_r1):
            angle = 2 * np.pi * i / num_r1
            centers.append([0.5 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle)])
            radii.append(0.12)
        # Ring 2 / remaining
        while len(centers) < n:
            angle = 2 * np.pi * len(centers) / (n - len(centers) + 1)
            centers.append([0.5 + 0.42 * np.cos(angle), 0.5 + 0.42 * np.sin(angle)])
            radii.append(0.08)
        cands.append((np.array(centers), np.array(radii)))

        # 3. Random valid-ish layout
        pts = np.random.rand(n, 2) * 0.6 + 0.2
        rads = np.full(n, 0.05)
        cands.append((pts, rads))

        return cands

    candidates = get_initial_candidates()
    
    # Add perturbed versions
    base_cands = list(candidates)
    for c, r in base_cands:
        for _ in range(3):
            candidates.append((c + np.random.normal(0, 0.02, c.shape), np.clip(r * np.random.uniform(0.9, 1.1, r.shape), 0.01, 0.4)))

    for init_c, init_r in candidates:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        init_c, init_r = make_valid(init_c, init_r)
        if not is_valid(init_c, init_r):
            continue

        # Flatten variables: x0 = [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([init_c[:, 0], init_c[:, 1], init_r])

        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2 * n:])

        def obj_grad(x):
            grad = np.zeros(3 * n)
            grad[2 * n:] = -1.0
            return grad

        # Constraints
        cons = []

        # 1. Boundary constraints: r <= x <= 1-r => x - r >= 0, 1 - r - x >= 0
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2 * n + i],
                         'jac': lambda x, i=i: np.array([1.0 if j == i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})
            # 1 - r_i - x_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2 * n + i] - x[i],
                         'jac': lambda x, i=i: np.array([-1.0 if j == i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2 * n + i],
                         'jac': lambda x, i=i: np.array([1.0 if j == n + i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})
            # 1 - r_i - y_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2 * n + i] - x[n + i],
                         'jac': lambda x, i=i: np.array([-1.0 if j == n + i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})

        # 2. Non-overlap constraints: dist(i, j) >= r_i + r_j => dist^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    xi, yi, ri = x[i], x[n + i], x[2 * n + i]
                    xj, yj, rj = x[j], x[n + j], x[2 * n + j]
                    dx = xi - xj
                    dy = yi - yj
                    return dx*dx + dy*dy - (ri + rj)**2

                def dist_jac(x, i=i, j=j):
                    g = np.zeros(3 * n)
                    xi, yi, ri = x[i], x[n + i], x[2 * n + i]
                    xj, yj, rj = x[j], x[n + j], x[2 * n + j]
                    dx = xi - xj
                    dy = yi - yj
                    sum_r = ri + rj
                    # d/d xi
                    g[i] = 2 * dx
                    # d/d xj
                    g[j] = -2 * dx
                    # d/d yi
                    g[n + i] = 2 * dy
                    # d/d yj
                    g[n + j] = -2 * dy
                    # d/d ri
                    g[2 * n + i] = -2 * sum_r
                    # d/d rj
                    g[2 * n + j] = -2 * sum_r
                    return g

                cons.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

        # Bounds: radii >= 1e-5, coords in [0, 1]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=cons, bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.status in [0, 3, 4, 8]:
                opt_x = res.x
                c_opt = np.column_stack([opt_x[:n], opt_x[n:2*n]])
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        return best_packing

    # Fallback to simple valid grid if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * r + 0.05, (2 * j + 1) * r + 0.05] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.9)
    return make_valid(centers, radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
