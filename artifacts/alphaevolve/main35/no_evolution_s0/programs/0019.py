"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if np.any(radii <= 0) or np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        # containment
        if np.any(centers[:, 0] - radii < 0) or np.any(centers[:, 0] + radii > 1):
            return False
        if np.any(centers[:, 1] - radii < 0) or np.any(centers[:, 1] + radii > 1):
            return False
        # non-overlap
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def repair_packing(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink/expand radii to satisfy constraints
        # Non-overlap check and adjustment
        for _ in range(10):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    rs = radii[i] + radii[j]
                    if d < rs:
                        factor = d / rs
                        radii[i] *= factor * 0.999
                        radii[j] *= factor * 0.999
                        changed = True
                # Containment check
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            if not changed:
                break
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # 1. Grid layout with varying radii (larger in corners/edges)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        c_list, r_list = [], []
        for i in range(k):
            for j in range(k):
                if len(c_list) >= n:
                    break
                x = (2 * i + 1) / (2 * k)
                y = (2 * j + 1) / (2 * k)
                # make corners/edges larger
                dist_edge = min(x, 1-x, y, 1-y)
                r = r_base * (1.2 if dist_edge < 0.2 else 0.9)
                c_list.append([x, y])
                r_list.append(r)
        layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))

        # 2. Hexagonal-ish packing
        c_list, r_list = [], []
        row = 0
        y = 0.1
        while len(c_list) < n:
            x_offset = 0.05 if row % 2 == 0 else 0.12
            x = x_offset
            while x < 0.95 and len(c_list) < n:
                r = 0.08 if (x < 0.2 or x > 0.8 or y < 0.2 or y > 0.8) else 0.06
                c_list.append([x, y])
                r_list.append(r)
                x += 0.18
            y += 0.15
            row += 1
        layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))

        # 3. Random valid-ish layout
        np.random.seed(42)
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.full(n, 0.05)
        layouts.append((c, r))

        return layouts

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts()
    
    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.hstack([centers_init.flatten(), radii_init])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
            
        def grad_objective(x):
            g = np.zeros_like(x)
            g[2*n:] = -1.0
            return g

        # Constraints
        cons = []
        
        # Containment constraints: r <= x <= 1-r => x - r >= 0, 1 - r - x >= 0
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
            # r_i > 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.01})

        # Non-overlap constraints: dist(i, j) >= r_i + r_j => dist^2 >= (r_i + r_j)^2
        for i in range(n):
            for j in range(i + 1, n):
                def non_overlap(x, i=i, j=j):
                    xi, yi = x[i], x[n + i]
                    xj, yj = x[j], x[n + j]
                    ri, rj = x[2*n + i], x[2*n + j]
                    dx = xi - xj
                    dy = yi - yj
                    return dx*dx + dy*dy - (ri + rj)**2
                cons.append({'type': 'ineq', 'fun': non_overlap})

        # Bounds
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.5)] * n

        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, 
                           options={'maxiter': 100, 'ftol': 1e-4})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = repair_packing(c_opt, r_opt)
                score = np.sum(r_opt)
                if is_valid(c_opt, r_opt) and score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    # Fallback if optimization failed
    if best_centers is None or not is_valid(best_centers, best_radii):
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = repair_packing(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
