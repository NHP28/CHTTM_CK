"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def time_remaining():
        return time_budget - (time.perf_counter() - start_time)

    def is_valid(centers, radii):
        if np.any(radii <= 0) or np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        # containment
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # non-overlap
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
        np.fill_diagonal(dist, np.inf)
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # scale radii down if overlaps occur
        for _ in range(50):
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
            violation = r_sum - dist
            max_viol = np.max(violation)
            if max_viol <= 1e-11:
                break
            # Reduce radii slightly
            radii *= 0.99
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
        return centers, radii

    def generate_candidates(n):
        cands = []
        # 1. Square grid with slight size variation
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.45 / k
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    centers.append([(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k])
                    radii.append(r_base * (0.8 + 0.4 * ((i + j) % 2)))
        cands.append((np.array(centers), np.array(radii)))

        # 2. Hexagonal-like staggered rows
        centers = []
        radii = []
        rows = int(np.ceil(np.sqrt(n * 1.1)))
        cols = int(np.ceil(n / rows))
        r_hex = 0.45 / max(rows, cols)
        idx = 0
        for r_idx in range(rows):
            y = (r_idx + 0.5) / rows
            offset = 0.5 / cols if r_idx % 2 == 1 else 0.0
            for c_idx in range(cols):
                if idx < n:
                    x = (c_idx + 0.5) / cols + offset
                    if x + r_hex <= 1.0 and x - r_hex >= 0.0:
                        centers.append([x, y])
                        radii.append(r_hex * (0.9 + 0.2 * (idx % 3)))
                        idx += 1
        # Fill if needed
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(r_hex * 0.8)
        cands.append((np.array(centers[:n]), np.array(radii[:n])))

        # 3. Random valid-ish start with diverse radii
        np.random.seed(42)
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii = np.random.uniform(0.04, 0.12, size=n)
        centers, radii = make_valid(centers, radii)
        cands.append((centers, radii))

        return cands

    best_centers, best_radii = None, None
    best_score = -1.0

    candidates = generate_candidates(n)

    for init_centers, init_radii in candidates:
        if time_remaining() < 0.2:
            break
        
        # Optimize using SLSQP
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        # Constraints
        # 1. Containment: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        def constraint_containment(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(cx[i] - r[i])
                res.append(1.0 - cx[i] - r[i])
                res.append(cy[i] - r[i])
                res.append(1.0 - cy[i] - r[i])
            return np.array(res)

        # 2. Non-overlap: dist(i, j) >= r_i + r_j
        def constraint_overlap(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = (cx[i] - cx[j])**2 + (cy[i] - cy[j])**2
                    min_dist = r[i] + r[j]
                    res.append(dist_sq - min_dist**2)
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_containment},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])

        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 150, 'ftol': 1e-5})
            if res.success or res.nit > 0:
                opt_x = res.x
                centers = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                radii = opt_x[2*n:]
                centers, radii = make_valid(centers, radii)
                if is_valid(centers, radii):
                    score = np.sum(radii)
                    if score > best_score:
                        best_score = score
                        best_centers = centers
                        best_radii = radii
        except Exception:
            pass

    # Fallback to initial if optimization failed
    if best_centers is None:
        best_centers, best_radii = candidates[0]
        best_centers, best_radii = make_valid(best_centers, best_radii)

    # Try random restarts if time permits
    restart_count = 0
    while time_remaining() > 0.3 and restart_count < 5:
        restart_count += 1
        np.random.seed(restart_count * 123)
        # Perturb best found so far
        if best_centers is not None:
            pert_c = best_centers + np.random.normal(0, 0.01, size=best_centers.shape)
            pert_r = best_radii * np.random.uniform(0.95, 1.05, size=best_radii.shape)
            pert_c, pert_r = make_valid(pert_c, pert_r)
            x0 = np.concatenate([pert_c.flatten(), pert_r])
            try:
                res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                               options={'maxiter': 80, 'ftol': 1e-4})
                if res.success or res.nit > 0:
                    opt_x = res.x
                    centers = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                    radii = opt_x[2*n:]
                    centers, radii = make_valid(centers, radii)
                    if is_valid(centers, radii):
                        score = np.sum(radii)
                        if score > best_score:
                            best_score = score
                            best_centers = centers
                            best_radii = radii
            except Exception:
                pass

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
