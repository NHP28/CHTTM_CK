"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Containment
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
        np.fill_diagonal(dist, np.inf)
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
        # Iteratively push apart overlapping circles and fix containment
        for _ in range(50):
            changed = False
            for i in range(n):
                # Containment fix
                radii[i] = max(1e-5, min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1]))
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        changed = True
                        if d < 1e-8:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        overlap = min_d - d
                        centers[i] -= dir_vec * (overlap / 2)
                        centers[j] += dir_vec * (overlap / 2)
                centers[i] = np.clip(centers[i], radii[i], 1.0 - radii[i])
        
        # Final shrink to guarantee strict validity
        for _ in range(30):
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, np.newaxis] + radii[np.newaxis, :]
            violations = r_sum - dist
            max_viol = np.max(violations)
            if max_viol <= 1e-11 and \
               np.all(centers[:, 0] - radii >= -1e-11) and \
               np.all(centers[:, 0] + radii <= 1 + 1e-11) and \
               np.all(centers[:, 1] - radii >= -1e-11) and \
               np.all(centers[:, 1] + radii <= 1 + 1e-11):
                break
            radii *= 0.99
            centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
        return centers, radii

    def generate_candidates():
        cands = []
        
        # Candidate 1: Corner-heavy varied radii
        np.random.seed(42)
        c = np.zeros((n, 2))
        r = np.zeros(n)
        # Corners get larger radii
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85], [0.5, 0.5]]
        for i, pt in enumerate(corners[:min(n, len(corners))]):
            c[i] = pt
            r[i] = 0.12 + np.random.uniform(0, 0.03)
        for i in range(len(corners), n):
            c[i] = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
            r[i] = 0.06 + np.random.uniform(0, 0.04)
        cands.append(make_valid(c, r))

        # Candidate 2: Hex-ish layout
        c = np.zeros((n, 2))
        r = np.zeros(n)
        rows = int(np.ceil(np.sqrt(n)))
        idx = 0
        step = 1.0 / (rows + 1)
        for i in range(rows):
            for j in range(rows):
                if idx >= n:
                    break
                offset = 0.5 * step if (i % 2 == 1) else 0.0
                c[idx] = [(j + 1) * step + offset, (i + 1) * step]
                r[idx] = step * 0.38
                idx += 1
        if idx < n:
            for i in range(idx, n):
                c[i] = [np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)]
                r[i] = 0.05
        cands.append(make_valid(c, r))

        # Candidate 3: Random diverse sizes
        np.random.seed(1337)
        c = np.random.uniform(0.1, 0.9, size=(n, 2))
        r = np.random.uniform(0.04, 0.12, size=n)
        cands.append(make_valid(c, r))

        return cands

    best_centers = None
    best_radii = None
    best_score = -1.0

    candidates = generate_candidates()

    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([c_init.flatten(), r_init])
        
        def objective(x):
            return -np.sum(x[2*n:])

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        # Containment constraints
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*i else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if k == 2*i else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*i+1 else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if k == 2*i+1 else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n+i] + x[2*n+j])
                
                def dist_jac(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    d = np.sqrt(dx*dx + dy*dy)
                    if d < 1e-9:
                        d = 1e-9
                    g = np.zeros(3*n)
                    g[2*i] = dx / d
                    g[2*i+1] = dy / d
                    g[2*j] = -dx / d
                    g[2*j+1] = -dy / d
                    g[2*n+i] = -1.0
                    g[2*n+j] = -1.0
                    return g

                cons.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=cons, bounds=bounds,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                sol = res.x
                c_opt = sol[:2*n].reshape(n, 2)
                r_opt = sol[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt.copy()
                        best_radii = r_opt.copy()
        except Exception:
            pass

    if best_centers is None:
        # Fallback to simple valid grid if optimization fails
        k = int(np.ceil(np.sqrt(n)))
        r = 0.49 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
