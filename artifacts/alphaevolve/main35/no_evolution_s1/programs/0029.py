"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def get_initial_layouts(n):
        layouts = []
        
        # Layout 1: Perturbed grid
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        c = []
        for i in range(k):
            for j in range(k):
                if len(c) < n:
                    c.append([(2 * i + 1) * r_base, (2 * j + 1) * r_base])
        centers1 = np.array(c, dtype=float)
        radii1 = np.full(n, r_base * 0.9, dtype=float)
        layouts.append((centers1, radii1))
        
        # Layout 2: Larger corners/edges, smaller center
        centers2 = np.random.uniform(0.15, 0.85, size=(n, 2))
        # Place some specifically near corners
        if n >= 4:
            centers2[0] = [0.15, 0.15]
            centers2[1] = [0.85, 0.15]
            centers2[2] = [0.15, 0.85]
            centers2[3] = [0.85, 0.85]
        radii2 = np.full(n, 0.08, dtype=float)
        layouts.append((centers2, radii2))

        # Layout 3: Hexagonal-ish rows
        c3 = []
        row = 0
        while len(c3) < n:
            y = (row + 0.5) / (np.sqrt(n) * 0.8 + 1)
            x_offset = (row % 2) * 0.05
            col = 0
            while len(c3) < n and col < np.sqrt(n) + 1:
                x = x_offset + (col + 0.5) / (np.sqrt(n) * 0.8 + 1)
                if x < 1.0 and y < 1.0:
                    c3.append([x, y])
                col += 1
            row += 1
        centers3 = np.array(c3[:n], dtype=float)
        # clip into bounds
        radii3 = np.full(n, 0.06, dtype=float)
        layouts.append((centers3, radii3))

        return layouts

    def evaluate_and_repair(centers, radii):
        # Clip centers and radii to valid bounds
        r = np.clip(radii, 1e-5, 0.5)
        for i in range(len(r)):
            c = centers[i]
            c[0] = np.clip(c[0], r[i], 1.0 - r[i])
            c[1] = np.clip(c[1], r[i], 1.0 - r[i])
        
        # Enforce non-overlap by scaling down radii if needed
        for _ in range(5):
            overlap = False
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    min_dist = r[i] + r[j]
                    if dist < min_dist:
                        overlap = True
                        factor = dist / (min_dist + 1e-9) * 0.99
                        r[i] *= factor
                        r[j] *= factor
            if not overlap:
                break
        
        # Ensure box constraints
        for i in range(n):
            r[i] = min(r[i], centers[i][0], 1.0 - centers[i][0], centers[i][1], 1.0 - centers[i][1])
            r[i] = max(r[i], 1e-5)
            
        return centers, r

    layouts = get_initial_layouts(n)
    
    # Add perturbed versions
    extra_layouts = []
    for c, r in layouts:
        for _ in range(3):
            cp = c + np.random.normal(0, 0.02, size=c.shape)
            rp = r * np.random.uniform(0.8, 1.1, size=r.shape)
            extra_layouts.append(evaluate_and_repair(cp, rp))
    layouts.extend(extra_layouts)

    for initial_centers, initial_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.hstack([initial_centers.flatten(), initial_radii])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            rs = x[2*n:]
            return -np.sum(rs)
            
        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # 1. Box constraints for centers and radii
        # r_i <= x_i <= 1 - r_i  => x_i - r_i >= 0, 1 - r_i - x_i >= 0
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # r_i >= 1e-4
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-4,
                                'jac': lambda x, i=i: np.array([1.0 if k == 2*n + i else 0.0 for k in range(3*n)])})

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_constraint(i, j):
                    def fun(x):
                        dx = x[i] - x[j]
                        dy = x[n + i] - x[n + j]
                        rs = x[2*n + i] + x[2*n + j]
                        return dx*dx + dy*dy - rs*rs
                    def jac(x):
                        g = np.zeros_like(x)
                        dx = x[i] - x[j]
                        dy = x[n + i] - x[n + j]
                        rs = x[2*n + i] + x[2*n + j]
                        g[i] += 2 * dx
                        g[j] -= 2 * dx
                        g[n + i] += 2 * dy
                        g[n + j] -= 2 * dy
                        g[2*n + i] -= 2 * rs
                        g[2*n + j] -= 2 * rs
                        return g
                    return fun, jac
                
                f, j_func = make_overlap_constraint(i, j)
                constraints.append({'type': 'ineq', 'fun': f, 'jac': j_func})

        # Bounds for variables to keep solver stable
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_jac, constraints=constraints, 
                           bounds=bounds, options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cur_centers = res.x[:2*n].reshape((n, 2))
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = evaluate_and_repair(cur_centers, cur_radii)
                score = np.sum(cur_radii)
                if score > best_score:
                    best_score = score
                    best_centers = cur_centers.copy()
                    best_radii = cur_radii.copy()
        except Exception:
            continue

    if best_packing is None and best_score == -1.0:
        # Fallback to initial grid if everything failed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        return evaluate_and_repair(centers, radii)

    # Final fine-tuning scale down slightly to guarantee 100% validity within tolerance 1e-9
    best_radii *= 0.999999
    return evaluate_and_repair(best_centers, best_radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
