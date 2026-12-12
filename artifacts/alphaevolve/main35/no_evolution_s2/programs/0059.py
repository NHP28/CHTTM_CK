"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink slightly to avoid numerical issues
        radii = radii * 0.999
        for _ in range(5):
            changed = False
            for i in range(n):
                # boundaries
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(n):
                    if i == j:
                        continue
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        scale = d / (radii[i] + radii[j])
                        radii[i] *= scale * 0.999
                        radii[j] *= scale * 0.999
                        changed = True
            if not changed:
                break
        return centers, radii

    def evaluate(centers, radii):
        return np.sum(radii)

    def optimize_layout(init_centers, init_radii):
        x0 = np.hstack([init_centers.flatten(), init_radii])
        
        def objective(x):
            rs = x[2*n:]
            return -np.sum(rs)

        def jacobian(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        # Boundaries: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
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
            # r_i >= 1e-4
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-4,
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*n + i else 0.0 for k in range(3*n)])})

        # Pairwise non-overlap
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n + i] + x[2*n + j])
                
                def dist_jac(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    d = np.sqrt(dx*dx + dy*dy) + 1e-12
                    g = np.zeros(3*n)
                    g[i] = dx / d
                    g[j] = -dx / d
                    g[n + i] = dy / d
                    g[n + j] = -dy / d
                    g[2*n + i] = -1.0
                    g[2*n + j] = -1.0
                    return g

                cons.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

        options = {'maxiter': 100, 'ftol': 1e-6}
        try:
            res = minimize(objective, x0, method='SLSQP', jac=jacobian, constraints=cons, options=options)
            if res.success or res.status in [3, 4]: # 3/4 are iteration limits, often good
                opt_centers = res.x[:2*n].reshape((n, 2))
                opt_radii = res.x[2*n:]
                opt_centers, opt_radii = make_valid(opt_centers, opt_radii)
                return opt_centers, opt_radii
        except Exception:
            pass
        return make_valid(init_centers, init_radii)

    # Generate candidate initial layouts
    candidates = []

    # Layout 1: Grid with variable sizes (larger corners/edges)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    c_list = []
    r_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) >= n:
                break
            x = (i + 0.5) / k
            y = (j + 0.5) / k
            # Larger radii near boundaries/corners
            r = r_base * (1.2 if (i == 0 or i == k-1 or j == 0 or j == k-1) else 0.8)
            c_list.append([x, y])
            r_list.append(r)
    candidates.append((np.array(c_list[:n]), np.array(r_list[:n])))

    # Layout 2: Random valid layout
    np.random.seed(42)
    rc = np.random.uniform(0.1, 0.9, size=(n, 2))
    rr = np.full(n, 0.05)
    candidates.append(make_valid(rc, rr))

    # Layout 3: Hexagonal-ish layout
    c_list = []
    r_list = []
    rows = int(np.ceil(np.sqrt(n)))
    for row in range(rows):
        cols = rows
        for col in range(cols):
            if len(c_list) >= n:
                break
            x = (col + 0.5 + (0.5 if row % 2 == 1 else 0)) / (cols + 0.5)
            y = (row + 0.5) / (rows + 0.5)
            x = min(max(x, 0.1), 0.9)
            y = min(max(y, 0.1), 0.9)
            c_list.append([x, y])
            r_list.append(0.3 / rows)
    candidates.append((np.array(c_list[:n]), np.array(r_list[:n])))

    best_packing = None
    best_score = -1.0

    for centers, radii in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        opt_c, opt_r = optimize_layout(centers, radii)
        score = evaluate(opt_c, opt_r)
        if score > best_score:
            best_score = score
            best_packing = (opt_c, opt_r)

    # If time permits, perturb and re-optimize best
    while time.perf_counter() - start_time < time_budget * 0.85 and best_packing is not None:
        c, r = best_packing
        noise = np.random.normal(0, 0.02, size=c.shape)
        opt_c, opt_r = optimize_layout(c + noise, r * 0.95)
        score = evaluate(opt_c, opt_r)
        if score > best_score:
            best_score = score
            best_packing = (opt_c, opt_r)

    if best_packing is None:
        # Fallback
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
