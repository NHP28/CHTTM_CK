"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_valid_packing(centers, radii):
        # Ensure inside box
        radii = np.clip(radii, 1e-5, 0.5)
        for _ in range(50):
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            # Fix overlaps
            updated = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        updated = True
                        if d < 1e-8:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        excess = min_d - d
                        centers[i] -= dir_vec * (excess / 2)
                        centers[j] += dir_vec * (excess / 2)
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not updated:
                break
        return centers, radii

    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Grid with variable sizes
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        c = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        r = np.ones(n) * 0.08
        layouts.append((c, r))
        
        # Layout 2: Hexagonal-ish
        c = []
        r = []
        rows = int(np.ceil(np.sqrt(n)))
        for i in range(rows):
            cols = rows if i % 2 == 0 else rows - 1
            for j in range(cols):
                if len(c) >= n:
                    break
                x = (j + 0.5 * (i % 2) + 0.5) / rows
                y = (i + 0.5) / rows
                c.append([x, y])
                r.append(0.4 / rows)
        layouts.append((np.array(c[:n]), np.array(r[:n])))
        
        # Layout 3: Random diverse sizes
        np.random.seed(42)
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.random.uniform(0.03, 0.12, n)
        layouts.append(get_valid_packing(c, r))
        
        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Add random perturbations
    extra_layouts = []
    for c, r in layouts:
        for _ in range(3):
            np.random.seed()
            c_pert = c + np.random.normal(0, 0.02, c.shape)
            r_pert = r * np.random.uniform(0.8, 1.2, r.shape)
            extra_layouts.append(get_valid_packing(c_pert, r_pert))
    layouts.extend(extra_layouts)

    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        x0 = np.hstack([c_init.flatten(), r_init])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Containment constraints
        for i in range(n):
            def make_box_con_min_x(idx):
                return lambda x: x[idx] - x[2*n + idx]
            def make_box_con_max_x(idx):
                return lambda x: 1.0 - x[idx] - x[2*n + idx]
            def make_box_con_min_y(idx):
                return lambda x: x[n + idx] - x[2*n + idx]
            def make_box_con_max_y(idx):
                return lambda x: 1.0 - x[n + idx] - x[2*n + idx]
            
            constraints.append({'type': 'ineq', 'fun': make_box_con_min_x(i)})
            constraints.append({'type': 'ineq', 'fun': make_box_con_max_x(i)})
            constraints.append({'type': 'ineq', 'fun': make_box_con_min_y(i)})
            constraints.append({'type': 'ineq', 'fun': make_box_con_max_y(i)})
            
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_con(ii, jj):
                    return lambda x: np.hypot(x[ii] - x[jj], x[n + ii] - x[n + jj]) - (x[2*n + ii] + x[2*n + jj])
                constraints.append({'type': 'ineq', 'fun': make_overlap_con(i, j)})
                
        # Radius positivity
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-4, 0.5)] * n
        
        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_jac, constraints=constraints,
                           bounds=bounds, options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < -best_score:
                sc = -res.fun
                if sc > best_score:
                    curr_c = np.column_stack([res.x[:n], res.x[n:2*n]])
                    curr_r = res.x[2*n:]
                    # Validate
                    valid = True
                    for i in range(n):
                        if curr_r[i] <= 0 or curr_c[i, 0] < curr_r[i] - 1e-7 or curr_c[i, 0] > 1 - curr_r[i] + 1e-7:
                            valid = False
                        if curr_c[i, 1] < curr_r[i] - 1e-7 or curr_c[i, 1] > 1 - curr_r[i] + 1e-7:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(curr_c[i] - curr_c[j]) < curr_r[i] + curr_r[j] - 1e-7:
                                valid = False
                    if valid and sc > best_score:
                        best_score = sc
                        best_centers = curr_c
                        best_radii = curr_r
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple valid layout
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        return centers, radii

    # Final safe shrinkage to guarantee strict validity
    for _ in range(10):
        changed = False
        for i in range(n):
            best_radii[i] = min(best_radii[i], best_centers[i, 0], 1 - best_centers[i, 0],
                                          best_centers[i, 1], 1 - best_centers[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(best_centers[i] - best_centers[j])
                sum_r = best_radii[i] + best_radii[j]
                if d < sum_r:
                    excess = sum_r - d
                    best_radii[i] -= excess / 2.0
                    best_radii[j] -= excess / 2.0
                    changed = True
        if not changed:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
