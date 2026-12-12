"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def _validate(centers, radii, n):
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    # Check boundaries
    for i in range(n):
        x, y = centers[i]
        r = radii[i]
        if x - r < -1e-9 or x + r > 1.0 + 1e-9 or y - r < -1e-9 or y + r > 1.0 + 1e-9:
            return False
    # Check overlaps
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            if dist < radii[i] + radii[j] - 1e-7:
                return False
    return True

def _pack_score(centers, radii):
    return float(np.sum(radii))

def _make_initial_layouts(n):
    layouts = []
    
    # 1. Hexagonal-like / perturbed grid
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / (k + 0.5)
    cs = []
    for i in range(k):
        for j in range(k):
            if len(cs) < n:
                x = (2 * i + 1) * r
                y = (2 * j + 1) * r
                if i % 2 == 1:
                    y += r * 0.5
                cs.append([x, y])
    cs = np.array(cs[:n], dtype=float)
    # Clip to bounds
    rs = np.full(n, r * 0.9, dtype=float)
    for i in range(n):
        rs[i] = min(rs[i], cs[i, 0], 1.0 - cs[i, 0], cs[i, 1], 1.0 - cs[i, 1])
    layouts.append((cs.flatten(), rs))

    # 2. Variable radius layout: large corners, medium edges, small center
    cs2 = np.zeros((n, 2))
    rs2 = np.zeros(n)
    # 4 corners
    corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
    for i in range(min(n, 4)):
        cs2[i] = corners[i]
        rs2[i] = 0.14
    # Rest random / grid
    idx = 4
    grid_k = int(np.ceil(np.sqrt(max(1, n - 4))))
    step = 1.0 / (grid_k + 1)
    for i in range(grid_k):
        for j in range(grid_k):
            if idx < n:
                cs2[idx] = [(i + 1) * step, (j + 1) * step]
                rs2[idx] = 0.06
                idx += 1
    # Fill any remaining
    while idx < n:
        cs2[idx] = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
        rs2[idx] = 0.05
        idx += 1
    
    # Adjust to fit bounds
    for i in range(n):
        rs2[i] = min(rs2[i], cs2[i, 0], 1.0 - cs2[i, 0], cs2[i, 1], 1.0 - cs2[i, 1])
    layouts.append((cs2.flatten(), rs2))

    # 3. Random valid-ish layout
    np.random.seed(42)
    cs3 = np.random.uniform(0.2, 0.8, size=(n, 2))
    rs3 = np.full(n, 0.05)
    layouts.append((cs3.flatten(), rs3))

    return layouts

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Helper to unpack variables
    def unpack(v):
        centers = v[:2*n].reshape((n, 2))
        radii = v[2*n:]
        return centers, radii

    best_score = -1.0
    best_centers = None
    best_radii = None

    layouts = _make_initial_layouts(n)

    # SLSQP optimization
    for init_cs, init_rs in layouts:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        v0 = np.concatenate([init_cs, init_rs])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def obj(v):
            return -np.sum(v[2*n:])

        def obj_jac(v):
            jac = np.zeros_like(v)
            jac[2*n:] = -1.0
            return jac

        # Constraints
        constraints = []

        # 1. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j  =>  dist^2 - (r_i + r_j)^2 >= 0
        pair_i, pair_j = [], []
        for i in range(n):
            for j in range(i + 1, n):
                pair_i.append(i)
                pair_j.append(j)
        pair_i = np.array(pair_i)
        pair_j = np.array(pair_j)

        def constraint_overlap(v):
            centers, radii = unpack(v)
            diff = centers[pair_i] - centers[pair_j]
            dist_sq = np.sum(diff**2, axis=1)
            r_sum = radii[pair_i] + radii[pair_j]
            return dist_sq - r_sum**2

        def constraint_overlap_jac(v):
            centers, radii = unpack(v)
            num_pairs = len(pair_i)
            jac = np.zeros((num_pairs, 3 * n))
            
            diff = centers[pair_i] - centers[pair_j] # (P, 2)
            dist_sq = np.sum(diff**2, axis=1)
            r_sum = radii[pair_i] + radii[pair_j]
            
            for p_idx in range(num_pairs):
                i = pair_i[p_idx]
                j = pair_j[p_idx]
                dx = diff[p_idx, 0]
                dy = diff[p_idx, 1]
                ri = radii[i]
                rj = radii[j]
                
                # derivative w.r.t. x_i, y_i
                jac[p_idx, 2*i] = 2 * dx
                jac[p_idx, 2*i+1] = 2 * dy
                # w.r.t. x_j, y_j
                jac[p_idx, 2*j] = -2 * dx
                jac[p_idx, 2*j+1] = -2 * dy
                # w.r.t. r_i
                jac[p_idx, 2*n + i] = -2 * (ri + r_j)
                # w.r.t. r_j
                jac[p_idx, 2*n + j] = -2 * (ri + r_j)
            return jac

        constraints.append({'type': 'ineq', 'fun': constraint_overlap, 'jac': constraint_overlap_jac})

        # 2. Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        def constraint_bounds(v):
            centers, radii = unpack(v)
            res = []
            for i in range(n):
                x, y = centers[i]
                r = radii[i]
                res.append(x - r)
                res.append(1.0 - r - x)
                res.append(y - r)
                res.append(1.0 - r - y)
                res.append(r) # r > 0
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': constraint_bounds})

        # Bounds for variables: centers in [-1, 2], radii in [1e-5, 1.0]
        bounds = [( -1.0, 2.0 )]* (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                obj, v0, jac=obj_jac, method='SLSQP',
                bounds=bounds, constraints=constraints,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.status in [0, 4]: # 4 is max iter reached but might be valid
                centers, radii = unpack(res.x)
                # Ensure strictly valid by shrinking slightly if needed
                for _ in range(3):
                    # Check and fix overlaps / bounds
                    valid = True
                    for i in range(n):
                        x, y = centers[i]
                        r = radii[i]
                        r = min(r, x, 1.0-x, y, 1.0-y)
                        radii[i] = max(1e-5, r)
                    for i in range(n):
                        for j in range(i+1, n):
                            dist = np.linalg.norm(centers[i] - centers[j])
                            rs = radii[i] + radii[j]
                            if dist < rs:
                                scale = (dist / rs) * 0.9999
                                radii[i] *= scale
                                radii[j] *= scale
                    if _validate(centers, radii, n):
                        break

                if _validate(centers, radii, n):
                    sc = _pack_score(centers, radii)
                    if sc > best_score:
                        best_score = sc
                        best_centers = centers.copy()
                        best_radii = radii.copy()
        except Exception:
            pass

    # Fallback if nothing found
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        best_centers = np.array([[(2 * i + 1) * (0.5/k), (2 * j + 1) * (0.5/k)] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
