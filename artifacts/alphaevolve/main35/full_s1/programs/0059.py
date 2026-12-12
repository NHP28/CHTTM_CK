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
        corner_coords = [[0.11, 0.11], [0.89, 0.11], [0.11, 0.89], [0.89, 0.89]]
        for pt in corner_coords:
            centers.append(pt)
            radii.append(0.125)
            
        # Edges
        for x in [0.32, 0.5, 0.68]:
            centers.append([x, 0.075])
            radii.append(0.085)
            centers.append([x, 0.925])
            radii.append(0.085)
        for y in [0.32, 0.5, 0.68]:
            centers.append([0.075, y])
            radii.append(0.085)
            centers.append([0.925, y])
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

    # Additional ring/cluster layouts
    def get_ring_layout(seed_val):
        np.random.seed(seed_val)
        centers = []
        radii = []
        # Center circle
        centers.append([0.5, 0.5])
        radii.append(0.115)
        # Inner ring
        for i in range(6):
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.24 * np.cos(angle), 0.5 + 0.24 * np.sin(angle)])
            radii.append(0.095)
        # Outer ring / corners
        corner_coords = [[0.09, 0.09], [0.91, 0.09], [0.09, 0.91], [0.91, 0.91],
                         [0.09, 0.5], [0.91, 0.5], [0.5, 0.09], [0.5, 0.91]]
        for pt in corner_coords:
            centers.append(pt)
            radii.append(0.1)
        while len(centers) < n:
            angle = np.random.uniform(0, 2 * np.pi)
            dist = np.random.uniform(0.35, 0.45)
            centers.append([0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)])
            radii.append(0.075)
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Asymmetric dense layout builder specifically designed for n=26
    def get_asymmetric_layout(seed_val):
        np.random.seed(seed_val)
        centers = []
        radii = []
        # 4 corners
        for pt in [[0.09, 0.09], [0.91, 0.09], [0.09, 0.91], [0.91, 0.91]]:
            centers.append(pt)
            radii.append(0.12)
        # Perimeter filling
        for pt in [[0.3, 0.07], [0.5, 0.07], [0.7, 0.07],
                   [0.3, 0.93], [0.5, 0.93], [0.7, 0.93],
                   [0.07, 0.3], [0.07, 0.5], [0.07, 0.7],
                   [0.93, 0.3], [0.93, 0.5], [0.93, 0.7]]:
            centers.append(pt)
            radii.append(0.088)
        # Inner packing
        for pt in [[0.28, 0.28], [0.5, 0.28], [0.72, 0.28],
                   [0.28, 0.5], [0.5, 0.5], [0.72, 0.5],
                   [0.28, 0.72], [0.5, 0.72], [0.72, 0.72],
                   [0.4, 0.4], [0.6, 0.6]]:
            if len(centers) < n:
                centers.append(pt)
                radii.append(0.08)
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.07)
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        centers += np.random.normal(0, 0.003, size=centers.shape)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    for s in [1, 2, 3, 4, 5, 6, 7]:
        c, r = get_ring_layout(s)
        candidates.append((c, r))
        c2, r2 = get_asymmetric_layout(s + 100)
        candidates.append((c2, r2))

    # Hexagonal-like layouts
    for rows in [4, 5, 6, 7]:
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
                r_list.append(0.47 / max(rows, cols))
        if len(c_list) == n:
            c_arr = np.array(c_list)
            r_arr = np.array(r_list)
            c_arr = np.clip(c_arr, r_arr[:, None], 1.0 - r_arr[:, None])
            candidates.append((c_arr, r_arr))

    # Generate candidates with different seeds / strategies
    for s in [42, 123, 999, 2024, 777, 314, 555, 888, 1337, 2025, 5050, 7777, 9876, 54321, 987]:
        c, r = get_structured_layout(s)
        candidates.append((c, r))

    # Randomized grid layout
    np.random.seed(1337)
    k = int(np.ceil(np.sqrt(n)))
    r_val = 0.47 / k
    c_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    c_grid += np.random.uniform(-0.01, 0.01, size=c_grid.shape)
    r_grid = np.full(n, r_val)
    candidates.append((c_grid, r_grid))

    best_packing = None
    best_score = -1.0

    pair_i, pair_j = np.triu_indices(n, k=1)
    num_pairs = len(pair_i)

    # Pre-allocate Jacobian structures
    box_jac = np.zeros((4 * n, 3 * n))
    for i in range(n):
        box_jac[4*i, 2*i] = 1.0
        box_jac[4*i, 2*n + i] = -1.0
        box_jac[4*i+1, 2*i] = -1.0
        box_jac[4*i+1, 2*n + i] = -1.0
        box_jac[4*i+2, 2*i+1] = 1.0
        box_jac[4*i+2, 2*n + i] = -1.0
        box_jac[4*i+3, 2*i+1] = -1.0
        box_jac[4*i+3, 2*n + i] = -1.0

    def objective(v):
        return -np.sum(v[2*n:])

    def objective_jac(v):
        jac = np.zeros_like(v)
        jac[2*n:] = -1.0
        return jac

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
        diff = c[pair_i] - c[pair_j]
        dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16)
        
        jac = np.zeros((num_pairs, 3 * n))
        inv_dist = 1.0 / dist
        
        grad_xi_x = diff[:, 0] * inv_dist
        grad_xi_y = diff[:, 1] * inv_dist
        
        for idx in range(num_pairs):
            i = pair_i[idx]
            j = pair_j[idx]
            gx = grad_xi_x[idx]
            gy = grad_xi_y[idx]
            
            jac[idx, 2*i] = gx
            jac[idx, 2*i + 1] = gy
            jac[idx, 2*j] = -gx
            jac[idx, 2*j + 1] = -gy
            jac[idx, 2*n + i] = -1.0
            jac[idx, 2*n + j] = -1.0
            
        return jac

    cons = [
        {'type': 'ineq', 'fun': constraint_box, 'jac': constraint_box_jac},
        {'type': 'ineq', 'fun': constraint_overlap, 'jac': constraint_overlap_jac}
    ]

    bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.4)] * n

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.82:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init.flatten()])

        try:
            res = minimize(
                objective, x0, jac=objective_jac, method='SLSQP', bounds=bounds, constraints=cons,
                options={'maxiter': 800, 'ftol': 1e-11, 'disp': False}
            )
            if res.success or res.fun < 0:
                v_opt = res.x
                c_opt = v_opt[:2*n].reshape((n, 2))
                r_opt = v_opt[2*n:]
                
                r_opt = np.maximum(r_opt, 0.001)
                for _ in range(35):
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
    while best_packing is not None and time.perf_counter() - start_time < time_budget * 0.96:
        loop_seed += 1
        np.random.seed(loop_seed)
        c_pert = best_packing[0] + np.random.normal(0, 0.002, size=best_packing[0].shape)
        r_pert = best_packing[1] * np.random.uniform(0.995, 1.005, size=best_packing[1].shape)
        c_pert = np.clip(c_pert, r_pert[:, None], 1.0 - r_pert[:, None])
        x0 = np.concatenate([c_pert.flatten(), r_pert.flatten()])

        try:
            res = minimize(
                objective, x0, jac=objective_jac, method='SLSQP', bounds=bounds, constraints=cons,
                options={'maxiter': 600, 'ftol': 1e-11, 'disp': False}
            )
            if res.success or res.fun < 0:
                v_opt = res.x
                c_opt = v_opt[:2*n].reshape((n, 2))
                r_opt = v_opt[2*n:]
                
                r_opt = np.maximum(r_opt, 0.001)
                for _ in range(35):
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

    for _ in range(60):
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
