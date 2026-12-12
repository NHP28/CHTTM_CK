"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        tol = 1e-9
        if np.any(radii <= 0) or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(centers - radii < -tol) or np.any(centers + radii > 1 + tol):
            return False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                if dist < radii[i] + radii[j] - tol:
                    return False
        return True

    def make_valid(centers, radii):
        # Shrink/adjust to strictly valid
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(5):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-12:
                            dir = np.array([1.0, 0.0])
                        else:
                            dir = (centers[j] - centers[i]) / d
                        overlap = min_d - d
                        centers[i] -= dir * (overlap * 0.5)
                        centers[j] += dir * (overlap * 0.5)
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        # Final safe reduction if needed
        for i in range(n):
            r_max = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = min(radii[i], r_max)
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                s = radii[i] + radii[j]
                if s > d:
                    # scale down both proportionally
                    factor = d / s
                    radii[i] *= factor * 0.99999
                    radii[j] *= factor * 0.99999
        return centers, radii

    def get_initial_layouts():
        layouts = []
        
        # Layout 1: Grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        # Make some larger, some smaller
        for i in range(n):
            radii[i] = r * (0.8 + 0.4 * ((i % 3) == 0))
        layouts.append((centers, radii))

        # Layout 2: Hexagonal-ish / concentric
        centers = []
        radii = []
        # Corners get bigger circles
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85], [0.5, 0.5], [0.5, 0.15], [0.5, 0.85], [0.15, 0.5], [0.85, 0.5]]
        for c in corners[:min(n, len(corners))]:
            centers.append(c)
            radii.append(0.12)
        while len(centers) < n:
            angle = len(centers) * 2.4
            rad_dist = 0.25 + 0.15 * np.sin(len(centers))
            cx = 0.5 + rad_dist * np.cos(angle)
            cy = 0.5 + rad_dist * np.sin(angle)
            centers.append([cx, cy])
            radii.append(0.06)
        layouts.append((np.array(centers), np.array(radii)))

        # Layout 3: Random valid-ish
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.full(n, 0.05)
        layouts.append((centers, radii))

        return layouts

    best_packing = None
    best_score = -1.0

    layouts = get_initial_layouts()
    
    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        init_c, init_r = make_valid(init_c, init_r)
        
        x0 = np.hstack([init_c.flatten(), init_r])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])

        def obj_grad(x):
            g = np.zeros(3*n)
            g[2*n:] = -1.0
            return g

        constraints = []
        
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            def c_xmin(x, i=i): return x[i] - x[2*n+i]
            def c_xmax(x, i=i): return 1.0 - x[i] - x[2*n+i]
            def c_ymin(x, i=i): return x[n+i] - x[2*n+i]
            def c_ymax(x, i=i): return 1.0 - x[n+i] - x[2*n+i]
            constraints.append({'type': 'ineq', 'fun': c_xmin})
            constraints.append({'type': 'ineq', 'fun': c_xmax})
            constraints.append({'type': 'ineq', 'fun': c_ymin})
            constraints.append({'type': 'ineq', 'fun': c_ymax})

        # Non-overlap constraints: dist >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def c_dist(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n+i] - x[n+j]
                    return np.sqrt(dx*dx + dy*dy + 1e-16) - (x[2*n+i] + x[2*n+j])
                constraints.append({'type': 'ineq', 'fun': c_dist})

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.001, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=constraints, bounds=bounds,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

    if best_packing is not None:
        return best_packing

    # Fallback default valid packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.4 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return make_valid(centers, radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
