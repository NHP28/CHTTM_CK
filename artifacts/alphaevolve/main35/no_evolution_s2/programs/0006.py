"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # containment
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # overlap
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        r_sum = radii[:, None] + radii[None, :]
        np.fill_diagonal(dist, np.inf)
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink/adjust radii to ensure validity
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        
        # Iterative adjustment
        for _ in range(50):
            diff_mat = dist - (radii[:, None] + radii[None, :])
            viols = diff_mat < 0
            if not np.any(viols):
                break
            # Reduce radii of overlapping pairs slightly
            for i in range(n):
                for j in range(i + 1, n):
                    if dist[i, j] < radii[i] + radii[j]:
                        excess = (radii[i] + radii[j] - dist[i, j]) / 2.0 + 1e-8
                        radii[i] = max(1e-4, radii[i] - excess)
                        radii[j] = max(1e-4, radii[j] - excess)
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            
        return centers, radii

    def generate_candidates():
        cands = []
        
        # 1. Grid based with varying radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        pts = []
        rads = []
        for i in range(k):
            for j in range(k):
                if len(pts) < n:
                    pts.append([(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k])
                    rads.append(r)
        cands.append((np.array(pts), np.array(rads)))

        # 2. Asymmetric / corner-focused / random perturbations
        np.random.seed(42)
        for _ in range(5):
            pts = np.random.uniform(0.2, 0.8, size=(n, 2))
            # Put some near corners
            if n >= 4:
                pts[0] = [0.1, 0.1]
                pts[1] = [0.9, 0.1]
                pts[2] = [0.1, 0.9]
                pts[3] = [0.9, 0.9]
            rads = np.random.uniform(0.05, 0.15, size=n)
            pts, rads = make_valid(pts, rads)
            cands.append((pts, rads))

        # 3. Hexagonal-ish layout
        pts = []
        rads = []
        row = 0
        y = 0.1
        while len(pts) < n:
            x_step = 0.2
            x = 0.1 + (row % 2) * 0.1
            while x <= 0.9 and len(pts) < n:
                pts.append([x, y])
                rads.append(0.08)
                x += x_step
            y += 0.15
            row += 1
        if len(pts) < n:
            while len(pts) < n:
                pts.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
                rads.append(0.05)
        pts = np.array(pts[:n])
        rads = np.array(rads[:n])
        pts, rads = make_valid(pts, rads)
        cands.append((pts, rads))

        return cands

    best_centers = None
    best_radii = None
    best_score = -1.0

    candidates = generate_candidates()

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            rads = x[2*n:]
            return -np.sum(rads)

        # Constraints
        cons = []
        
        # 1. Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[idx] - x[2*n + idx]})       # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[idx] - x[2*n + idx] })  # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[n + idx] - x[2*n + idx]})     # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[n + idx] - x[2*n + idx]}) # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*n + idx] - 1e-4})           # r_i >= 1e-4

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def overlap_constr(x, i=i, j=j):
                    xi, yi, ri = x[i], x[n + i], x[2*n + i]
                    xj, yj, rj = x[j], x[n + j], x[2*n + j]
                    dx = xi - xj
                    dy = yi - yj
                    return np.sqrt(dx*dx + dy*dy) - (ri + rj)
                cons.append({'type': 'ineq', 'fun': overlap_constr})

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                cur_centers = np.column_stack((res.x[:n], res.x[n:2*n]))
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = make_valid(cur_centers, cur_radii)
                if is_valid(cur_centers, cur_radii):
                    score = np.sum(cur_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = cur_centers.copy()
                        best_radii = cur_radii.copy()
        except Exception:
            continue

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to simple valid grid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
