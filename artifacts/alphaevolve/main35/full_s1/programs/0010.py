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
        
        # 4 corners with larger circles
        corner_coords = [[0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88]]
        for pt in corner_coords:
            centers.append(pt)
            radii.append(0.11)
            
        # Edges (closer to boundaries)
        edge_coords = [
            [0.32, 0.07], [0.5, 0.07], [0.68, 0.07],
            [0.32, 0.93], [0.5, 0.93], [0.68, 0.93],
            [0.07, 0.32], [0.07, 0.5], [0.07, 0.68],
            [0.93, 0.32], [0.93, 0.5], [0.93, 0.68]
        ]
        for pt in edge_coords:
            centers.append(pt)
            radii.append(0.085)
            
        # Interior Hexagonal / Grid structure
        interior_coords = [
            [0.28, 0.28], [0.5, 0.28], [0.72, 0.28],
            [0.28, 0.5],  [0.5, 0.5],  [0.72, 0.5],
            [0.28, 0.72], [0.5, 0.72], [0.72, 0.72],
            [0.38, 0.4],  [0.62, 0.4], [0.38, 0.6], [0.62, 0.6]
        ]
        for pt in interior_coords:
            if len(centers) < n:
                centers.append(pt)
                radii.append(0.075)
                
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.06)
            
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        
        centers += np.random.normal(0, 0.008, size=centers.shape)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Generate diverse seed candidates
    for s in [42, 123, 999, 2024, 777, 314, 555, 888, 101, 202]:
        c, r = get_structured_layout(s)
        candidates.append((c, r))

    # Add hexagonal packed layout variant
    np.random.seed(42)
    hx = []
    hy = []
    # Row by row hexagonal layout approximation
    rows = [0.1, 0.28, 0.46, 0.64, 0.82, 0.93]
    for row_idx, y in enumerate(rows):
        offset = 0.08 if row_idx % 2 == 1 else 0.0
        x_vals = np.linspace(0.1 + offset, 0.9 - offset, 5)
        for x in x_vals:
            hx.append(x)
            hy.append(y)
    c_hex = np.column_stack((hx, hy))[:n]
    r_hex = np.full(n, 0.075)
    c_hex += np.random.uniform(-0.01, 0.01, size=c_hex.shape)
    candidates.append((c_hex, r_hex))

    best_packing = None
    best_score = -1.0

    pair_i, pair_j = np.triu_indices(n, k=1)

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.88:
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
            {'type': 'ineq', 'fun': constraint_box},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = minimize(
                objective, x0, method='SLSQP', constraints=cons,
                options={'maxiter': 700, 'ftol': 1e-10, 'disp': False}
            )
            if res.success or res.fun < 0:
                v_opt = res.x
                c_opt = v_opt[:2*n].reshape((n, 2))
                r_opt = v_opt[2*n:]
                
                r_opt = np.maximum(r_opt, 0.001)
                for _ in range(25):
                    box_ok = np.all(c_opt[:, 0] - r_opt >= 0) and \
                             np.all(c_opt[:, 0] + r_opt <= 1) and \
                             np.all(c_opt[:, 1] - r_opt >= 0) and \
                             np.all(c_opt[:, 1] + r_opt <= 1)
                    diff = c_opt[pair_i] - c_opt[pair_j]
                    dist = np.sqrt(np.sum(diff * diff, axis=1))
                    overlap_ok = np.all(dist >= r_opt[pair_i] + r_opt[pair_j] - 1e-12)

                    if box_ok and overlap_ok:
                        break
                    r_opt *= 0.9997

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

    for _ in range(40):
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
