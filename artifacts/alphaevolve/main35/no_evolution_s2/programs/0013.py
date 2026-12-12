"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal-ish layout
        centers = []
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        dx = 1.0 / (cols + 1)
        dy = 1.0 / (rows + 1)
        for i in range(rows):
            for j in range(cols):
                if len(centers) >= n:
                    break
                x = (j + 1) * dx + (0.5 * dx if i % 2 == 1 else 0.0)
                y = (i + 1) * dy
                centers.append([x, y])
        centers = np.array(centers[:n])
        # Ensure inside
        radii = np.full(n, 0.03)
        for i in range(n):
            radii[i] = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1], 0.05)
        layouts.append((centers.flatten(), radii))
        
        # 2. Random layout with larger circles near corners/edges and smaller inside
        np.random.seed(42)
        for seed in range(5):
            np.random.seed(seed * 100 + n)
            c = np.random.uniform(0.15, 0.85, (n, 2))
            # Place some near corners
            if n >= 4:
                c[0] = [0.1, 0.1]
                c[1] = [0.9, 0.1]
                c[2] = [0.1, 0.9]
                c[3] = [0.9, 0.9]
            r = np.random.uniform(0.02, 0.08, n)
            layouts.append((c.flatten(), r))
            
        return layouts

    def objective(x_vars):
        # maximize sum of radii -> minimize negative sum of radii
        radii = x_vars[2*n:]
        return -np.sum(radii)

    def obj_grad(x_vars):
        grad = np.zeros_like(x_vars)
        grad[2*n:] = -1.0
        return grad

    def get_constraints():
        cons = []
        
        # Containment constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 
                         'fun': lambda x, i=i: x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*i else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 
                         'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if k == 2*i else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 
                         'fun': lambda x, i=i: x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*i+1 else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 
                         'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if k == 2*i+1 else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # r_i >= 1e-4
            cons.append({'type': 'ineq',
                         'fun': lambda x, i=i: x[2*n+i] - 1e-4,
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*n+i else 0.0 for k in range(3*n)])})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_con(i, j):
                    def fun(x):
                        xi, yi, ri = x[2*i], x[2*i+1], x[2*n+i]
                        xj, yj, rj = x[2*j], x[2*j+1], x[2*n+j]
                        dx = xi - xj
                        dy = yi - yj
                        dist = np.sqrt(dx*dx + dy*dy + 1e-16)
                        return dist - (ri + rj)
                    def jac(x):
                        xi, yi, ri = x[2*i], x[2*i+1], x[2*n+i]
                        xj, yj, rj = x[2*j], x[2*j+1], x[2*n+j]
                        dx = xi - xj
                        dy = yi - yj
                        dist = np.sqrt(dx*dx + dy*dy + 1e-16)
                        g = np.zeros(3*n)
                        if dist > 1e-12:
                            g[2*i] = dx / dist
                            g[2*i+1] = dy / dist
                            g[2*j] = -dx / dist
                            g[2*j+1] = -dy / dist
                        g[2*n+i] = -1.0
                        g[2*n+j] = -1.0
                        return g
                    return fun, jac
                
                f, j_func = make_overlap_con(i, j)
                cons.append({'type': 'ineq', 'fun': f, 'jac': j_func})
        return cons

    layouts = generate_initial_layouts(n)
    constraints = get_constraints()

    best_score = -1.0
    best_centers = None
    best_radii = None

    # Fallback valid packing
    k = int(np.ceil(np.sqrt(n)))
    r_fallback = 0.4 / (k + 1)
    fallback_centers = np.array([[(i + 1) / (k + 1), (j + 1) / (k + 1)] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r_fallback * 0.8)
    
    best_centers = fallback_centers
    best_radii = fallback_radii
    best_score = np.sum(fallback_radii)

    for layout_idx, (c_flat, r_init) in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        x0 = np.concatenate([c_flat, r_init])
        
        # Bounds: centers in [0, 1], radii in [0, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-4, 0.5)] * n
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                current_score = -res.fun
                if current_score > best_score:
                    # Verify validity strictly
                    c_cand = res.x[:2*n].reshape((n, 2))
                    r_cand = res.x[2*n:]
                    
                    # Shrink slightly to guarantee validity against floating point issues
                    r_cand *= 0.9999
                    
                    # Check containment
                    valid = True
                    for i in range(n):
                        xi, yi, ri = c_cand[i, 0], c_cand[i, 1], r_cand[i]
                        if ri <= 0 or xi - ri < -1e-9 or xi + ri > 1.000000001 or yi - ri < -1e-9 or yi + ri > 1.000000001:
                            valid = False
                            break
                    # Check overlaps
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                dist = np.linalg.norm(c_cand[i] - c_cand[j])
                                if dist < (r_cand[i] + r_cand[j] - 1e-9):
                                    valid = False
                                    break
                            if not valid:
                                break
                    
                    if valid and current_score > best_score:
                        best_score = current_score
                        best_centers = c_cand
                        best_radii = r_cand
        except Exception:
            continue

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
