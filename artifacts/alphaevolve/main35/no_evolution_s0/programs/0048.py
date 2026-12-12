"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse initial configurations
    configs = []
    
    # Config 1: Hexagonal-ish lattice with gradient sizes
    # Place larger circles near corners/edges and smaller inside
    xs, ys, rs = [], [], []
    k = int(np.ceil(np.sqrt(n)))
    for i in range(k):
        for j in range(k):
            if len(xs) >= n:
                break
            x = (i + 0.5) / k
            y = (j + 0.5) / k
            # Distance from center
            dist_center = np.sqrt((x - 0.5)**2 + (y - 0.5)**2)
            r = 0.05 + 0.1 * (1.0 - dist_center)
            xs.append(x)
            ys.append(y)
            rs.append(r)
    configs.append((np.column_stack([xs, ys]), np.array(rs)))

    # Config 2: Spiral / concentric arrangement
    xs, ys, rs = [], [], []
    for i in range(n):
        angle = 2.4 * i
        r_dist = 0.4 * np.sqrt(i / max(1, n - 1))
        x = 0.5 + r_dist * np.cos(angle)
        y = 0.5 + r_dist * np.sin(angle)
        r = np.clip(0.06 + 0.04 * (1.0 - r_dist), 0.02, 0.15)
        xs.append(np.clip(x, r, 1-r))
        ys.append(np.clip(y, r, 1-r))
        rs.append(r)
    configs.append((np.column_stack([xs, ys]), np.array(rs)))

    # Config 3: Random perturbed with varied sizes
    np.random.seed(42)
    xs = np.random.uniform(0.1, 0.9, n)
    ys = np.random.uniform(0.1, 0.9, n)
    rs = np.random.uniform(0.04, 0.12, n)
    configs.append((np.column_stack([xs, ys]), rs))

    best_centers = None
    best_radii = None
    best_score = -1.0

    def objective(var):
        # maximize sum of radii -> minimize negative sum
        # var: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        rs = var[2*n:]
        return -np.sum(rs)

    def jacobian(var):
        # gradient of objective
        grad = np.zeros_like(var)
        grad[2*n:] = -1.0
        return grad

    # Constraints builder
    def get_constraints(n):
        cons = []
        # Box constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, i=i: v[i] - v[2*n + i],
                         'jac': lambda v, i=i: np.array([1.0 if idx == i else (-1.0 if idx == 2*n + i else 0.0) for idx in range(3*n)])})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, i=i: 1.0 - v[i] - v[2*n + i],
                         'jac': lambda v, i=i: np.array([-1.0 if idx == i else (-1.0 if idx == 2*n + i else 0.0) for idx in range(3*n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, i=i: v[n + i] - v[2*n + i],
                         'jac': lambda v, i=i: np.array([1.0 if idx == n + i else (-1.0 if idx == 2*n + i else 0.0) for idx in range(3*n)])})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, i=i: 1.0 - v[n + i] - v[2*n + i],
                         'jac': lambda v, i=i: np.array([-1.0 if idx == n + i else (-1.0 if idx == 2*n + i else 0.0) for idx in range(3*n)])})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_cons(i, j):
                    def fun(v):
                        xi, yi, ri = v[i], v[n+i], v[2*n+i]
                        xj, yj, rj = v[j], v[n+j], v[2*n+j]
                        dx = xi - xj
                        dy = yi - yj
                        return np.sqrt(dx*dx + dy*dy) - (ri + rj)
                    def jac(v):
                        g = np.zeros_like(v)
                        xi, yi, ri = v[i], v[n+i], v[2*n+i]
                        xj, yj, rj = v[j], v[n+j], v[2*n+j]
                        dx = xi - xj
                        dy = yi - yj
                        dist = np.sqrt(dx*dx + dy*dy)
                        if dist < 1e-12:
                            dist = 1e-12
                        # wrt xi, xj, yi, yj, ri, rj
                        g[i] = dx / dist
                        g[j] = -dx / dist
                        g[n+i] = dy / dist
                        g[n+j] = -dy / dist
                        g[2*n+i] = -1.0
                        g[2*n+j] = -1.0
                        return g
                    return fun, jac

                f, j_func = make_dist_cons(i, j)
                cons.append({'type': 'ineq', 'fun': f, 'jac': j_func})
        return cons

    constraints = get_constraints(n)

    # Bounds for variables: x, y in [0, 1], r in [0.001, 0.5]
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

    for centers_init, radii_init in configs:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break

        x0 = np.concatenate([centers_init[:, 0], centers_init[:, 1], radii_init])

        try:
            res = minimize(objective, x0, method='SLSQP', jac=jacobian, bounds=bounds, constraints=constraints,
                           options={'maxiter': 100, 'ftol': 1e-5})
            
            if res.success or res.fun < 0:
                sol = res.x
                c_sol = np.column_stack([sol[:n], sol[n:2*n]])
                r_sol = sol[2*n:]
                
                # Feasibility check & slight shrink to ensure absolute validity
                valid = True
                # Check bounds
                r_sol = np.maximum(r_sol, 1e-6)
                c_sol[:, 0] = np.clip(c_sol[:, 0], r_sol, 1.0 - r_sol)
                c_sol[:, 1] = np.clip(c_sol[:, 1], r_sol, 1.0 - r_sol)

                # Check pairwise distances and adjust if needed
                for i in range(n):
                    for j in range(i + 1, n):
                        d = np.linalg.norm(c_sol[i] - c_sol[j])
                        req = r_sol[i] + r_sol[j]
                        if d < req - 1e-9:
                            # Scale down radii slightly
                            scale = (d - 1e-8) / req
                            if scale > 0:
                                r_sol[i] *= scale * 0.999
                                r_sol[j] *= scale * 0.999

                score = np.sum(r_sol)
                if score > best_score:
                    best_score = score
                    best_centers = c_sol
                    best_radii = r_sol
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple valid grid if optimization failed completely
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
