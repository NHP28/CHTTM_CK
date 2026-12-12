"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1.0 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1.0 + 1e-9):
            return False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                if dist < radii[i] + radii[j] - 1e-9:
                    return False
        return True

    def make_valid(centers, radii):
        # Scale down radii if necessary to make strictly valid
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(20):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if dist < req:
                        if dist > 1e-8:
                            overlap = (req - dist) / 2.0
                            dir_vec = (centers[j] - centers[i]) / dist
                            centers[i] -= dir_vec * overlap
                            centers[j] += dir_vec * overlap
                        radii[i] *= 0.99
                        radii[j] *= 0.99
                        changed = True
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not changed:
                break
        return centers, radii

    def generate_candidates():
        cands = []
        
        # 1. Grid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        cands.append((centers, radii))
        
        # 2. Hexagonal-ish packing
        centers_hex = []
        r_hex = 0.12
        y = r_hex
        row = 0
        while len(centers_hex) < n and y <= 1.0 - r_hex:
            x_offset = (r_hex * np.sqrt(3)) / 2 if row % 2 == 1 else 0.0
            x = r_hex + x_offset
            while len(centers_hex) < n and x <= 1.0 - r_hex:
                centers_hex.append([x, y])
                x += r_hex * np.sqrt(3)
            y += r_hex * 1.5
            row += 1
        if len(centers_hex) == n:
            cands.append((np.array(centers_hex), np.full(n, r_hex * 0.85)))

        # 3. Random diverse sizes
        np.random.seed(42)
        for _ in range(5):
            centers_rand = np.random.uniform(0.1, 0.9, size=(n, 2))
            radii_rand = np.random.uniform(0.03, 0.12, size=n)
            cands.append((centers_rand, radii_rand))
            
        return cands

    best_centers, best_radii = None, None
    best_score = -1.0

    candidates = generate_candidates()
    
    # Also add a simple fallback
    fallback_centers, fallback_radii = make_valid(*candidates[0])
    best_centers, best_radii = fallback_centers, fallback_radii
    best_score = np.sum(best_radii)

    # Optimization loop
    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        centers_init, radii_init = make_valid(centers_init, radii_init)
        
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Objective: maximize sum of radii -> minimize -sum(radii)
        def obj(x):
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            jac = np.zeros_like(x)
            jac[2*n:] = -1.0
            return jac

        # Constraints
        constraints = []
        
        # Containment constraints:
        # x_i - r_i >= 0 -> r_i - x_i <= 0
        # 1 - x_i - r_i >= 0 -> r_i + x_i <= 1
        for i in range(n):
            # x_i >= r_i
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # x_i <= 1 - r_i
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i >= r_i
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # y_i <= 1 - r_i
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
            # r_i >= 0.01
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.01})

        # Non-overlap constraints: dist >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_constraint(i, j):
                    def constraint_fun(x):
                        xi, yi, ri = x[i], x[n + i], x[2*n + i]
                        xj, yj, rj = x[j], x[n + j], x[2*n + j]
                        dist_sq = (xi - xj)**2 + (yi - yj)**2
                        return dist_sq - (ri + rj)**2
                    return constraint_fun
                constraints.append({'type': 'ineq', 'fun': make_overlap_constraint(i, j)})

        # Bounds
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                obj, x0, method='SLSQP', jac=obj_jac, constraints=constraints, bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-5}
            )
            if res.success or res.status in [3, 4]: # 3/4 are iteration limit / minor issues
                cand_centers = res.x[:2*n].reshape((n, 2))
                cand_radii = res.x[2*n:]
                cand_centers, cand_radii = make_valid(cand_centers, cand_radii)
                if is_valid(cand_centers, cand_radii):
                    score = np.sum(cand_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = cand_centers
                        best_radii = cand_radii
        except Exception:
            continue

    # Final guarantee of validity
    best_centers, best_radii = make_valid(best_centers, best_radii)
    if not is_valid(best_centers, best_radii):
        return fallback_centers, fallback_radii

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
