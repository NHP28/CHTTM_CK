"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    candidates = []
    
    def get_structured_layout(seed_val):
        np.random.seed(seed_val)
        centers = []
        radii = []
        
        # 4 corners with larger radii
        corner_coords = [[0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88]]
        for pt in corner_coords:
            centers.append(pt)
            radii.append(0.125)
            
        # Edges
        for x in [0.3, 0.5, 0.7]:
            centers.append([x, 0.08])
            radii.append(0.082)
            centers.append([x, 0.92])
            radii.append(0.082)
        for y in [0.3, 0.5, 0.7]:
            centers.append([0.08, y])
            radii.append(0.082)
            centers.append([0.92, y])
            radii.append(0.082)
            
        # Interior
        grid_pts = [
            [0.3, 0.3], [0.5, 0.3], [0.7, 0.3],
            [0.3, 0.5], [0.5, 0.5], [0.7, 0.5],
            [0.3, 0.7], [0.5, 0.7], [0.7, 0.7]
        ]
        for pt in grid_pts:
            if len(centers) < n:
                centers.append(pt)
                radii.append(0.088)
                
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.065)
            
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        
        centers += np.random.normal(0, 0.005, size=centers.shape)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Hexagonal-like layouts with various row counts
    for rows in [4, 5, 6]:
        cols = int(np.ceil(n / rows))
        c_list = []
        r_list = []
        for i in range(rows):
            for j in range(cols):
                if len(c_list) >= n:
                    break
                x = (j + 0.5 * (i % 2) + 0.5) / (cols + 0.5)
                y = (i + 0.5) / (rows + 0.5)
                c_list.append([x, y])
                r_list.append(0.46 / max(rows, cols))
        if len(c_list) == n:
            c_arr = np.array(c_list)
            r_arr = np.array(r_list)
            c_arr = np.clip(c_arr, r_arr[:, None], 1.0 - r_arr[:, None])
            candidates.append((c_arr, r_arr))

    # Generate candidates with different seeds / strategies
    for s in [42, 123, 999, 2024, 777, 314, 555, 888, 1337, 2048, 512, 100]:
        c, r = get_structured_layout(s)
        candidates.append((c, r))

    # Randomized grid layout
    np.random.seed(1337)
    k = int(np.ceil(np.sqrt(n)))
    r_val = 0.46 / k
    c_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    c_grid += np.random.uniform(-0.01, 0.01, size=c_grid.shape)
    r_grid = np.full(n, r_val)
    candidates.append((c_grid, r_grid))

    best_packing = None
    best_score = -1.0

    pair_i, pair_j = np.triu_indices(n, k=1)

    # Analytic Jacobian functions for faster SLSQP convergence
    def jac_objective(v):
        j = np.zeros_like(v)
        j[2*n:] = -1.0
        return j

    def jac_constraint_box(v):
        c = v[:2*n].reshape((n, 2))
        r = v[2*n:]
        j = np.zeros((4 * n, 3 * n))
        for i in range(n):
            # x_i - r_i >= 0
            j[4*i, i] = 1.0
            j[4*i, 2*n + i] = -1.0
            # 1 - r_i - x_i >= 0
            j[4*i+1, i] = -1.0
            j[4*i+1, 2*n + i] = -1.0
            # y_i - r_i >= 0
            j[4*i+2, n + i] = 1.0
            j[4*i+2, 2*n + i] = -1.0
            # 1 - r_i - y_i >= 0
            j[4*i+3, n + i] = -1.0
            j[4*i+3, 2*n + i] = -1.0
        return j

    def jac_constraint_overlap(v):
        c = v[:2*n].reshape((n, 2))
        r = v[2*n:]
        num_pairs = len(pair_i)
        j = np.zeros((num_pairs, 3 * n))
        diff = c[pair_i] - c[pair_j]
        dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16)
        
        for idx, (i, j_idx) in enumerate(zip(pair_i, pair_j)):
            d = dist[idx]
            dx = (c[i, 0] - c[j_idx, 0]) / d
            dy = (c[i, 1] - c[j_idx, 1]) / d
            
            # w.r.t x_i, y_i, x_j, y_j
            j[idx, i] = dx
            j[idx, n + i] = dy
            j[idx, j_idx] = -dx
            j[idx, n + j_idx] = -dy
            
            # w.r.t r_i and r_j
            j[idx, 2*n + i] = -1.0
            j[idx, 2*n + j_idx] = -1.0
        return j

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.72:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init.flatten()])

        def objective(v):
            return -np.sum(v[2*n:])

        def constraint_box(v):
            c = v[:2*n].reshape((n, 2))
            r = v[2*n:]
            res = np.empty(4 * n)
            res[0::4] = c[:, 0] - r
            res[1::4] = 1.0 - r - c[:, 0]
            res[2::4] = c[:, 1] - r
            res[3::4] = 1.0 - r - c[:, 1]
            return res

        def constraint_overlap(v):
            c = v[:2*n].reshape((n, 2))
            r = v[2*n:]
            diff = c[pair_i] - c[pair_j]
            dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16)
            return dist - (r[pair_i] + r[pair_j])

        cons = [
            {'type': 'ineq', 'fun': constraint_box, 'jac': jac_constraint_box},
            {'type': 'ineq', 'fun': constraint_overlap, 'jac': jac_constraint_overlap}
        ]

        bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.45)] * n

        try:
            res = minimize(
                objective, x0, method='SLSQP', jac=jac_objective, bounds=bounds, constraints=cons,
                options={'maxiter': 600, 'ftol': 1e-11, 'disp': False}
            )
            if res.success or res.fun < 0:
                v_opt = res.x
                c_opt = v_opt[:2*n].reshape((n, 2))
                r_opt = v_opt[2*n:]
                
                r_opt = np.maximum(r_opt, 0.001)
                for _ in range(30):
                    box_ok = np.all(c_opt[:, 0] - r_opt >= 0) and \
                             np.all(c_opt[:, 0] + r_opt <= 1) and \
                             np.all(c_opt[:, 1] - r_opt >= 0) and \
                             np.all(c_opt[:, 1] + r_opt <= 1)
                    diff = c_opt[pair_i] - c_opt[pair_j]
                    dist = np.sqrt(np.sum(diff * diff, axis=1))
                    overlap_ok = np.all(dist >= r_opt[pair_i] + r_opt[pair_j] - 1e-12)

                    if box_ok and overlap_ok:
                        break
                    r_opt *= 0.9995

                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    # Use remaining time budget to perturb the best packing and re-optimize aggressively
    loop_seed = 0
    while best_packing is not None and time.perf_counter() - start_time < time_budget * 0.92:
        loop_seed += 1
        np.random.seed(loop_seed)
        c_pert = best_packing[0] + np.random.normal(0, 0.003, size=best_packing[0].shape)
        r_pert = best_packing[1] * np.random.uniform(0.985, 1.015, size=best_packing[1].shape)
        c_pert = np.clip(c_pert, r_pert[:, None], 1.0 - r_pert[:, None])
        x0 = np.concatenate([c_pert.flatten(), r_pert.flatten()])

        def objective(v):
            return -np.sum(v[2*n:])

        def constraint_box(v):
            c = v[:2*n].reshape((n, 2))
            r = v[2*n:]
            res = np.empty(4 * n)
            res[0::4] = c[:, 0] - r
            res[1::4] = 1.0 - r - c[:, 0]
            res[2::4] = c[:, 1] - r
            res[3::4] = 1.0 - r - c[:, 1]
            return res

        def constraint_overlap(v):
            c = v[:2*n].reshape((n, 2))
            r = v[2*n:]
            diff = c[pair_i] - c[pair_j]
            dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16)
            return dist - (r[pair_i] + r[pair_j])

        cons = [
            {'type': 'ineq', 'fun': constraint_box, 'jac': jac_constraint_box},
            {'type': 'ineq', 'fun': constraint_overlap, 'jac': jac_constraint_overlap}
        ]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.45)] * n

        try:
            res = minimize(
                objective, x0, method='SLSQP', jac=jac_objective, bounds=bounds, constraints=cons,
                options={'maxiter': 400, 'ftol': 1e-11, 'disp': False}
            )
            if res.success or res.fun < 0:
                v_opt = res.x
                c_opt = v_opt[:2*n].reshape((n, 2))
                r_opt = v_opt[2*n:]
                
                r_opt = np.maximum(r_opt, 0.001)
                for _ in range(30):
                    box_ok = np.all(c_opt[:, 0] - r_opt >= 0) and \
                             np.all(c_opt[:, 0] + r_opt <= 1) and \
                             np.all(c_opt[:, 1] - r_opt >= 0) and \
                             np.all(c_opt[:, 1] + r_opt <= 1)
                    diff = c_opt[pair_i] - c_opt[pair_j]
                    dist = np.sqrt(np.sum(diff * diff, axis=1))
                    overlap_ok = np.all(dist >= r_opt[pair_i] + r_opt[pair_j] - 1e-12)

                    if box_ok and overlap_ok:
                        break
                    r_opt *= 0.9995

                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        centers, radii = best_packing
    else:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.46 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)

    for _ in range(50):
        valid = True
        for i in range(n):
            if centers[i, 0] - radii[i] < 0 or centers[i, 0] + radii[i] > 1 or \
               centers[i, 1] - radii[i] < 0 or centers[i, 1] + radii[i] > 1:
                valid = False
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-11:
                    valid = False
        if valid:
            break
        radii *= 0.9997

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
