"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _validate(centers, radii, n):
    tol = 1e-9
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    # Containment
    if np.any(centers[:, 0] - radii < -tol) or np.any(centers[:, 0] + radii > 1 + tol):
        return False
    if np.any(centers[:, 1] - radii < -tol) or np.any(centers[:, 1] + radii > 1 + tol):
        return False
    # Overlaps
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            if dist < (radii[i] + radii[j] - tol):
                return False
    return True

def _enforce_valid(centers, radii, n):
    tol = 1e-8
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    for _ in range(5):
        for i in range(n):
            for j in range(i + 1, n):
                diff = centers[i] - centers[j]
                dist = np.linalg.norm(diff)
                min_dist = radii[i] + radii[j] + tol
                if dist < min_dist:
                    if dist > 1e-12:
                        shift = (min_dist - dist) * 0.5 * diff / dist
                    else:
                        shift = np.array([min_dist * 0.70710678, min_dist * 0.70710678])
                    centers[i] += shift
                    centers[j] -= shift
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    
    # Scale down radii if any overlap remains
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
        if radii[i] < 1e-4:
            radii[i] = 1e-4
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            sum_r = radii[i] + radii[j]
            if dist < sum_r:
                factor = dist / sum_r * 0.999
                radii[i] *= factor
                radii[1] *= factor
    return centers, radii

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout():
        # Mix of sizes: some large corner/edge circles, medium, and small
        np.random.seed()
        c = []
        r = []
        # Corners (larger)
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for pt in corners:
            c.append(pt)
            r.append(0.12 + np.random.uniform(0, 0.03))
        # Edges
        edges = [[0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88]]
        for pt in edges:
            c.append(pt)
            r.append(0.10 + np.random.uniform(0, 0.02))
        
        # Fill rest randomly with varying radii
        while len(c) < n:
            pt = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
            rad = np.random.uniform(0.04, 0.09)
            # check distance to existing
            ok = True
            for existing_pt, existing_r in zip(c, r):
                if np.linalg.norm(np.array(pt) - np.array(existing_pt)) < rad + existing_r + 0.02:
                    ok = False
                    break
            if ok or len(c) > n - 3:
                c.append(pt)
                r.append(rad)
                
        centers = np.array(c[:n], dtype=float)
        radii = np.array(r[:n], dtype=float)
        return _enforce_valid(centers, radii, n)

    best_packing = None
    best_score = -1.0
    
    # Try multiple runs until time budget is nearly exhausted
    while time.perf_counter() - start_time < time_budget * 0.85:
        centers_init, radii_init = generate_initial_layout()
        x0 = np.hstack([centers_init.flatten(), radii_init])
        
        def objective(x):
            # maximize sum of radii -> minimize negative sum
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # r_i >= 1e-4
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-4,
                                'jac': lambda x, i=i: np.array([1.0 if k == 2*n + i else 0.0 for k in range(3*n)])})

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n + i] + x[2*n + j])
                
                def dist_jac(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    d = np.sqrt(dx*dx + dy*dy)
                    if d < 1e-12:
                        d = 1e-12
                    g = np.zeros(3*n)
                    g[i] = dx / d
                    g[j] = -dx / d
                    g[n + i] = dy / d
                    g[n + j] = -dy / d
                    g[2*n + i] = -1.0
                    g[2*n + j] = -1.0
                    return g

                constraints.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_jac, constraints=constraints, bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cur_centers = np.column_stack([res.x[:n], res.x[n:2*n]])
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = _enforce_valid(cur_centers, cur_radii, n)
                if _validate(cur_centers, cur_radii, n):
                    score = np.sum(cur_radii)
                    if score > best_score:
                        best_score = score
                        best_packing = (cur_centers.copy(), cur_radii.copy())
        except Exception:
            pass

    if best_packing is not None:
        return best_packing

    # Fallback to valid grid/perturbed if optimizer failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.9)
    centers, radii = _enforce_valid(centers, radii, n)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
