"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        tol = 1e-9
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # containment
        if np.any(centers[:, 0] - radii < -tol) or np.any(centers[:, 0] + radii > 1 + tol):
            return False
        if np.any(centers[:, 1] - radii < -tol) or np.any(centers[:, 1] + radii > 1 + tol):
            return False
        # overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - tol):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        tol = 1e-9
        for _ in range(50):
            changed = False
            # containment
            for i in range(n):
                r = radii[i]
                if centers[i, 0] < r:
                    centers[i, 0] = r; changed = True
                elif centers[i, 0] > 1 - r:
                    centers[i, 0] = 1 - r; changed = True
                if centers[i, 1] < r:
                    centers[i, 1] = r; changed = True
                elif centers[i, 1] > 1 - r:
                    centers[i, 1] = 1 - r; changed = True
            # overlaps
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    d = np.sqrt(np.sum(diff**2))
                    min_d = radii[i] + radii[j] + 1e-8
                    if d < min_d:
                        changed = True
                        if d < 1e-12:
                            dir = np.array([1.0, 0.0])
                        else:
                            dir = diff / d
                        push = (min_d - d) / 2.0
                        centers[i] += dir * push
                        centers[j] -= dir * push
            if not changed:
                break
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        
        # Shrink radii slightly if needed to strictly satisfy constraints
        for _ in range(20):
            valid = True
            if np.any(centers[:, 0] - radii < -1e-12) or np.any(centers[:, 0] + radii > 1 + 1e-12):
                valid = False
            if np.any(centers[:, 1] - radii < -1e-12) or np.any(centers[:, 1] + radii > 1 + 1e-12):
                valid = False
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, None] + radii[None, :]
            if np.any(dist < r_sum - 1e-12):
                valid = False
            if valid:
                break
            radii *= 0.995

        return centers, radii

    def optimize_layout(init_centers, init_radii):
        x0 = np.hstack([init_centers.flatten(), init_radii])
        
        def obj(x):
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            jac = np.zeros_like(x)
            jac[2*n:] = -1.0
            return jac

        constraints = []
        
        # Containment constraints
        for i in range(n):
            # x_i - r_i >= 0
            def c_xmin(x, i=i): return x[i] - x[2*n + i]
            def c_xmin_jac(x, i=i):
                j = np.zeros_like(x)
                j[i] = 1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': c_xmin, 'jac': c_xmin_jac})
            
            # 1 - x_i - r_i >= 0
            def c_xmax(x, i=i): return 1.0 - x[i] - x[2*n + i]
            def c_xmax_jac(x, i=i):
                j = np.zeros_like(x)
                j[i] = -1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': c_xmax, 'jac': c_xmax_jac})
            
            # y_i - r_i >= 0
            def c_ymin(x, i=i): return x[n + i] - x[2*n + i]
            def c_ymin_jac(x, i=i):
                j = np.zeros_like(x)
                j[n + i] = 1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': c_ymin, 'jac': c_ymin_jac})
            
            # 1 - y_i - r_i >= 0
            def c_ymax(x, i=i): return 1.0 - x[n + i] - x[2*n + i]
            def c_ymax_jac(x, i=i):
                j = np.zeros_like(x)
                j[n + i] = -1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': c_ymax, 'jac': c_ymax_jac})
            
            # r_i >= 1e-4
            def c_rmin(x, i=i): return x[2*n + i] - 1e-4
            def c_rmin_jac(x, i=i):
                j = np.zeros_init(x) if hasattr(np, 'zeros_init') else np.zeros_like(x)
                j[2*n + i] = 1.0
                return j
            constraints.append({'type': 'ineq', 'fun': c_rmin, 'jac': c_rmin_jac})

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def c_dist(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n + i] + x[2*n + j])
                def c_dist_jac(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    d = np.sqrt(dx*dx + dy*dy)
                    if d < 1e-12:
                        d = 1e-12
                    j_arr = np.zeros_like(x)
                    j_arr[i] = dx / d
                    j_arr[j] = -dx / d
                    j_arr[n + i] = dy / d
                    j_arr[n + j] = -dy / d
                    j_arr[2*n + i] = -1.0
                    j_arr[2*n + j] = -1.0
                    return j_arr
                constraints.append({'type': 'ineq', 'fun': c_dist, 'jac': c_dist_jac})

        options = {'maxiter': 100, 'ftol': 1e-6}
        try:
            res = minimize(obj, x0, method='SLSQP', jac=obj_jac, constraints=constraints, options=options)
            opt_x = res.x
            opt_centers = np.column_stack((opt_x[:n], opt_x[n:2*n]))
            opt_radii = opt_x[2*n:]
            return make_valid(opt_centers, opt_radii)
        except Exception:
            return init_centers, init_radii

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Generate initial candidates
    candidates = []
    
    # Candidate 1: Grid with variable initial radii (smaller corners/edges)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    c_list = []
    r_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) >= n:
                continue
            x = (2 * i + 1) / (2 * k)
            y = (2 * j + 1) / (2 * k)
            # make corner/edge ones potentially larger or smaller
            r = r_base * (0.8 + 0.4 * np.random.rand())
            c_list.append([x, y])
            r_list.append(r)
    candidates.append((np.array(c_list[:n]), np.array(r_list[:n])))

    # Candidate 2: Hexagonal-ish layout
    c_list = []
    r_list = []
    rows = int(np.ceil(np.sqrt(n * 1.2)))
    count = 0
    for r_idx in range(rows):
        y = (r_idx + 0.5) / rows
        cols = int(np.ceil(np.sqrt(n)))
        for c_idx in range(cols):
            if count >= n:
                break
            x = (c_idx + 0.5 + (0.5 if r_idx % 2 == 1 else 0.0001)) / (cols + 0.5)
            if x > 0.05 and x < 0.95 and y > 0.05 and y < 0.95:
                c_list.append([x, y])
                r_list.append(0.3 / rows)
                count += 1
    while len(c_list) < n:
        c_list.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        r_list.append(0.05)
    candidates.append((np.array(c_list[:n]), np.array(r_list[:n])))

    # Candidate 3: Random valid-ish layout
    np.random.seed(42)
    c_list = []
    r_list = []
    for _ in range(n):
        c_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        r_list.append(np.random.uniform(0.04, 0.08))
    candidates.append((np.array(c_list), np.array(r_list)))

    # Try optimizing each candidate and perturbations
    for init_c, init_r in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        init_c, init_r = make_valid(init_c, init_r)
        opt_c, opt_r = optimize_layout(init_c, init_r)
        if is_valid(opt_c, opt_r):
            score = np.sum(opt_r)
            if score > best_score:
                best_score = score
                best_centers = opt_c
                best_radii = opt_r

    # If time permits, run randomized restarts around the best
    while time.perf_counter() - start_time < time_budget * 0.9 and best_centers is not None:
        noise_c = best_centers + np.random.normal(0, 0.02, best_centers.shape)
        noise_r = best_radii * np.random.uniform(0.9, 1.1, best_radii.shape)
        noise_c, noise_r = make_valid(noise_c, noise_r)
        opt_c, opt_r = optimize_layout(noise_c, noise_r)
        if is_valid(opt_c, opt_r):
            score = np.sum(opt_r)
            if score > best_score:
                best_score = score
                best_centers = opt_c
                best_radii = opt_r
        else:
            break

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
