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
        corner_coords = [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]]
        for pt in corner_coords:
            centers.append(pt)
            radii.append(0.125)
            
        # Edges
        for x in [0.3, 0.5, 0.7]:
            centers.append([x, 0.07])
            radii.append(0.085)
            centers.append([x, 0.93])
            radii.append(0.085)
        for y in [0.3, 0.5, 0.7]:
            centers.append([0.07, y])
            radii.append(0.085)
            centers.append([0.93, y])
            radii.append(0.085)
            
        # Interior
        grid_pts = [
            [0.3, 0.3], [0.5, 0.3], [0.7, 0.3],
            [0.3, 0.5], [0.5, 0.5], [0.7, 0.5],
            [0.3, 0.7], [0.5, 0.7], [0.7, 0.7]
        ]
        for pt in grid_pts:
            if len(centers) < n:
                centers.append(pt)
                radii.append(0.09)
                
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.065)
            
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        
        centers += np.random.normal(0, 0.005, size=centers.shape)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Additional ring-based candidate layout
    def get_ring_layout(seed_val):
        np.random.seed(seed_val)
        centers = []
        radii = []
        # Center circle
        centers.append([0.5, 0.5])
        radii.append(0.11)
        # Inner ring (6 circles)
        for i in range(6):
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.25 * np.cos(angle), 0.5 + 0.25 * np.sin(angle)])
            radii.append(0.09)
        # Outer ring / corners / edges to fill n=26
        corner_coords = [[0.09, 0.09], [0.91, 0.09], [0.09, 0.91], [0.91, 0.91],
                         [0.09, 0.5], [0.91, 0.5], [0.5, 0.09], [0.5, 0.91]]
        for pt in corner_coords:
            if len(centers) < n:
                centers.append(pt)
                radii.append(0.095)
        while len(centers) < n:
            angle = len(centers) * 2 * np.pi / (n - len(centers) + 1)
            centers.append([0.5 + 0.38 * np.cos(angle), 0.5 + 0.38 * np.sin(angle)])
            radii.append(0.075)
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        centers += np.random.normal(0, 0.003, size=centers.shape)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Hexagonal-like layouts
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
                r_list.append(0.45 / max(rows, cols))
        if len(c_list) == n:
            c_arr = np.array(c_list)
            r_arr = np.array(r_list)
            c_arr = np.clip(c_arr, r_arr[:, None], 1.0 - r_arr[:, None])
            candidates.append((c_arr, r_arr))

    # Generate candidates with different seeds / strategies
    for s in [42, 123, 999, 2024, 777, 314, 555, 888, 1337, 2025]:
        c, r = get_structured_layout(s)
        candidates.append((c, r))
        c2, r2 = get_ring_layout(s + 100)
        candidates.append((c2, r2))

    # Randomized grid layout
    np.random.seed(1337)
    k = int(np.ceil(np.sqrt(n)))
    r_val = 0.45 / k
    c_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    c_grid += np.random.uniform(-0.015, 0.015, size=c_grid.shape)
    r_grid = np.full(n, r_val)
    candidates.append((c_grid, r_grid))

    best_packing = None
    best_score = -1.0

    pair_i, pair_j = np.triu_indices(n, k=1)
    num_pairs = len(pair_i)

    # Pre-allocate gradient arrays for efficiency
    obj_jac = np.zeros(3 * n)
    obj_jac[2*n:] = -1.0

    box_jac = np.zeros((4 * n, 3 * n))
    for i in range(n):
        # x_i - r_i >= 0
        box_jac[4*i, 2*i] = 1.0
        box_jac[4*i, 2*n + i] = -1.0
        # 1 - r_i - x_i >= 0
        box_jac[4*i+1, 2*i] = -1.0
        box_jac[4*i+1, 2*n + i] = -1.0
        # y_i - r_i >= 0
        box_jac[4*i+2, 2*i+1] = 1.0
        box_jac[4*i+2, 2*n + i] = -1.0
        # 1 - r_i - y_i >= 0
        box_jac[4*i+3, 2*i+1] = -1.0
        box_jac[4*i+3, 2*n + i] = -1.0

    def objective(v):
        return -np.sum(v[2*n:])

    def objective_jac(v):
        return obj_jac

    def constraint_box(v):
        c = v[:2*n].reshape((n, 2))
        r = v[2*n:]
        res = np.empty(4 * n)
        res[0::4] = c[:, 0] - r
        res[1::4] = 1.0 - r - c[:, 0]
        res[2::4] = c[:, 1] - r
        res[3::4] = 1.0 - r - c[:, 1]
        return res

    def constraint_box_jac(v):
        return box_jac

    def constraint_overlap(v):
        c = v[:2*n].reshape((n, 2))
        r = v[2*n:]
        diff = c[pair_i] - c[pair_j]
        dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16)
        return dist - (r[pair_i] + r[pair_j])

    def constraint_overlap_jac(v):
        c = v[:2*n].reshape((n, 2))
        r = v[2*n:]
        diff = c[pair_i] - c[pair_j] # (num_pairs, 2)
        dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16) # (num_pairs,)
        
        jac = np.zeros((num_pairs, 3 * n))
        inv_dist = 1.0 / dist
        dx = diff[:, 0] * inv_dist
        dy = diff[:, 1] * inv_dist

        for p_idx in range(num_pairs):
            i = pair_i[p_idx]
            j = pair_j[p_idx]
            
            jac[p_idx, 2*i] = dx[p_idx]
            jac[p_idx, 2*i+1] = dy[p_idx]
            jac[p_idx, 2*j] = -dx[p_idx]
            jac[p_idx, 2*j+1] = -dy[p_idx]
            
            jac[p_idx, 2*n + i] = -1.0
            jac[p_idx, 2*n + j] = -1.0
            
        return jac

    cons = [
        {'type': 'ineq', 'fun': constraint_box, 'jac': constraint_box_jac},
        {'type': 'ineq', 'fun': constraint_overlap, 'jac': constraint_overlap_jac}
    ]

    bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.45)] * n

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.75:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init.flatten()])

        try:
            res = minimize(
                objective, x0, jac=objective_jac, method='SLSQP', bounds=bounds, constraints=cons,
                options={'maxiter': 700, 'ftol': 1e-10, 'disp': False}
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

    # Use remaining time budget to perturb the best packing and re-optimize
    loop_seed = 0
    while best_packing is not None and time.perf_counter() - start_time < time_budget * 0.90:
        loop_seed += 1
        np.random.seed(loop_seed)
        c_pert = best_packing[0] + np.random.normal(0, 0.004, size=best_packing[0].shape)
        r_pert = best_packing[1] * np.random.uniform(0.98, 1.02, size=best_packing[1].shape)
        c_pert = np.clip(c_pert, r_pert[:, None], 1.0 - r_pert[:, None])
        x0 = np.concatenate([c_pert.flatten(), r_pert.flatten()])

        try:
            res = minimize(
                objective, x0, jac=objective_jac, method='SLSQP', bounds=bounds, constraints=cons,
                options={'maxiter': 500, 'ftol': 1e-10, 'disp': False}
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
        r = 0.45 / k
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
        radii *= 0.9995

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
