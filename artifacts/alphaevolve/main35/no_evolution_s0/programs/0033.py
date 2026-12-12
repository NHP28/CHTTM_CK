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
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-12) or np.any(centers[:, 0] + radii > 1 + 1e-12):
            return False
        if np.any(centers[:, 1] - radii < -1e-12) or np.any(centers[:, 1] + radii > 1 + 1e-12):
            return False
        # Pairwise distances
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        req = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist < req - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        # Shrink radii iteratively if needed
        for _ in range(50):
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            req = radii[:, np.newaxis] + radii[np.newaxis, :]
            violation = req - dist
            max_v = np.max(violation)
            if max_v < 1e-11:
                break
            # Reduce radii slightly
            radii = radii - 0.5 * np.max(np.maximum(0, violation), axis=1)
            radii = np.maximum(radii, 1e-5)
            centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        # Also check boundaries
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1 - centers[:, 1])
        radii = np.maximum(radii, 1e-5)
        return centers, radii

    def generate_candidates():
        cands = []
        # 1. Grid with size variations (larger corners/center)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        x = np.linspace(r_base, 1 - r_base, k)
        y = np.linspace(r_base, 1 - r_base, k)
        xx, yy = np.meshgrid(x, y)
        pts = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        if len(pts) < n:
            pts = np.vstack([pts, np.random.rand(n - len(pts), 2) * 0.8 + 0.1])
        rads = np.full(n, r_base)
        # Make corners slightly larger
        d_corner = np.sqrt((pts[:, 0] - 0.5)**2 + (pts[:, 1] - 0.5)**2)
        rads = np.clip(0.2 - 0.1 * d_corner, 0.02, 0.2)
        cands.append((pts, rads))

        # 2. Hexagonal-ish packing
        pts = []
        rows = int(np.ceil(np.sqrt(n * 1.2)))
        dy = 1.0 / (rows + 1)
        idx = 0
        for i in range(rows):
            y_val = (i + 1) * dy
            cols = int(np.ceil(np.sqrt(n)))
            dx = 1.0 / (cols + 1)
            offset = (i % 2) * (dx * 0.5)
            for j in range(cols):
                x_val = (j + 1) * dx + offset
                if 0.05 <= x_val <= 0.95 and 0.05 <= y_val <= 0.95:
                    pts.append([x_val, y_val])
                    idx += 1
                    if idx >= n:
                        break
            if idx >= n:
                break
        while len(pts) < n:
            pts.append([np.random.rand() * 0.8 + 0.1, np.random.rand() * 0.8 + 0.1])
        pts = np.array(pts[:n])
        rads = np.full(n, 0.05)
        cands.append((pts, rads))

        # 3. Random diverse sizes
        pts = np.random.rand(n, 2) * 0.8 + 0.1
        rads = np.random.rand(n) * 0.05 + 0.02
        cands.append((pts, rads))

        return cands

    def optimize_layout(centers, radii):
        x0 = np.concatenate([centers.ravel(), radii])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            rads = x[2*n:]
            return -np.sum(rads)

        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 
                                'fun': lambda x, i=i: x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if j == i else (-1.0 if j == 2*n + i else 0.0) for j in range(3*n)])})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 
                                'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if j == i else (-1.0 if j == 2*n + i else 0.0) for j in range(3*n)])})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 
                                'fun': lambda x, i=i: x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if j == n + i else (-1.0 if j == 2*n + i else 0.0) for j in range(3*n)])})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 
                                'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if j == n + i else (-1.0 if j == 2*n + i else 0.0) for j in range(3*n)])})
            # r_i >= 1e-4
            constraints.append({'type': 'ineq',
                                'fun': lambda x, i=i: x[2*n + i] - 1e-4,
                                'jac': lambda x, i=i: np.array([1.0 if j == 2*n + i else 0.0 for j in range(3*n)])})

        # Pairwise distance constraints: dist(i, j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    xi, yi = x[i], x[n + i]
                    xj, yj = x[j], x[n + j]
                    ri, rj = x[2*n + i], x[2*n + j]
                    return np.sqrt((xi - xj)**2 + (yi - yj)**2) - (ri + rj)
                
                def dist_jac(x, i=i, j=j):
                    g = np.zeros_like(x)
                    xi, yi = x[i], x[n + i]
                    xj, yj = x[j], x[n + j]
                    ri, rj = x[2*n + i], x[2*n + j]
                    dx = xi - xj
                    dy = yi - yj
                    d = np.sqrt(dx**2 + dy**2)
                    if d < 1e-12:
                        d = 1e-12
                    g[i] = dx / d
                    g[j] = -dx / d
                    g[n + i] = dy / d
                    g[n + j] = -dy / d
                    g[2*n + i] = -1.0
                    g[2*n + j] = -1.0
                    return g

                constraints.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

        # Bounds for variables
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-4, 0.5)] * n

        try:
            res = scipy.optimize.minimize(objective, x0, method='SLSQP', jac=obj_jac,
                                          constraints=constraints, bounds=bounds,
                                          options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < -0.1:
                opt_x = res.x
                c_opt = np.column_stack([opt_x[:n], opt_x[n:2*n]])
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    return c_opt, r_opt
        except Exception:
            pass
        return None

    best_centers, best_radii = generate_candidates()[0]
    best_centers, best_radii = make_valid(best_centers, best_radii)
    best_score = np.sum(best_radii)

    candidates = generate_candidates()
    for c, r in candidates:
        c, r = make_valid(c, r)
        if is_valid(c, r):
            score = np.sum(r)
            if score > best_score:
                best_score = score
                best_centers, best_radii = c, r

    # Try optimization on candidates
    for c, r in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        res = optimize_layout(c, r)
        if res is not None:
            c_opt, r_opt = res
            score = np.sum(r_opt)
            if score > best_score:
                best_score = score
                best_centers, best_radii = c_opt, r_opt

    # Multi-start perturbation loop using remaining time
    while time.perf_counter() - start_time < time_budget * 0.85:
        # Perturb best found so far
        noise_c = np.random.normal(0, 0.02, best_centers.shape)
        noise_r = np.random.normal(0, 0.005, best_radii.shape)
        new_c = np.clip(best_centers + noise_c, 0.05, 0.95)
        new_r = np.maximum(0.01, best_radii + noise_r)
        new_c, new_r = make_valid(new_c, new_r)
        
        res = optimize_layout(new_c, new_r)
        if res is not None:
            c_opt, r_opt = res
            score = np.sum(r_opt)
            if score > best_score:
                best_score = score
                best_centers, best_radii = c_opt, r_opt
        else:
            if is_valid(new_c, new_r):
                score = np.sum(new_r)
                if score > best_score:
                    best_score = score
                    best_centers, best_radii = new_c, new_r

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
