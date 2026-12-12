"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < 0) or np.any(centers[:, 0] + radii > 1):
            return False
        if np.any(centers[:, 1] - radii < 0) or np.any(centers[:, 1] + radii > 1):
            return False
        # Overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, None] + radii[None, :]
        if np.any(dist < min_dist - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(50):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, 0)
            min_dist = radii[:, None] + radii[None, :]
            violation = min_dist - dist
            np.fill_diagonal(violation, 0)
            violation = np.maximum(0, violation)
            if np.max(violation) < 1e-12:
                break
            # push apart
            for i in range(n):
                for j in range(i + 1, n):
                    if violation[i, j] > 0:
                        d = dist[i, j]
                        if d < 1e-8:
                            dir_vec = np.random.randn(2)
                            dir_vec /= np.linalg.norm(dir_vec)
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        shift = violation[i, j] * 0.5 * 1.01
                        centers[i] -= dir_vec * shift
                        centers[j] += dir_vec * shift
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        
        # Shrink radii slightly if needed
        for _ in range(20):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, None] + radii[None, :]
            max_over = np.max(min_dist - dist)
            if max_over <= 1e-11:
                break
            radii *= 0.99
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # 1. Simple grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        c = []
        r = []
        for i in range(k):
            for j in range(k):
                if len(c) < n:
                    x = (2 * i + 1) * r_base
                    y = (2 * j + 1) * r_base
                    c.append([x, y])
                    # vary radius based on position (larger near corners)
                    dist_corner = min(x, 1-x) + min(y, 1-y)
                    r.append(r_base * (0.8 + 0.4 * (1.0 - min(1.0, dist_corner))))
        layouts.append((np.array(c), np.array(r)))

        # 2. Hexagonal-like structure
        c = []
        r = []
        rows = int(np.ceil(np.sqrt(n * 1.1)))
        for i in range(rows):
            for j in range(rows):
                if len(c) < n:
                    x = (j + 0.5 * (i % 2) + 0.5) / (rows + 0.5)
                    y = (i + 0.5) / (rows + 0.5)
                    if 0.05 <= x <= 0.95 and 0.05 <= y <= 0.95:
                        c.append([x, y])
                        r.append(0.3 / rows)
        while len(c) < n:
            c.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            r.append(0.02)
        layouts.append((np.array(c[:n]), np.array(r[:n])))

        # 3. Corner/edge heavy layout
        c = []
        r = []
        # corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for pt in corners:
            if len(c) < n:
                c.append(pt)
                r.append(0.12)
        # edges
        edges = [[0.5, 0.15], [0.15, 0.5], [0.85, 0.5], [0.5, 0.85], [0.5, 0.5]]
        for pt in edges:
            if len(c) < n:
                c.append(pt)
                r.append(0.09)
        while len(c) < n:
            c.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            r.append(0.05)
        layouts.append((np.array(c[:n]), np.array(r[:n])))

        # 4. Random layout with diverse sizes
        c = []
        r = []
        for _ in range(n):
            c.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            r.append(np.random.uniform(0.03, 0.1))
        layouts.append((np.array(c), np.array(r)))

        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = generate_initial_layouts()
    
    # Also add perturbed versions of initial layouts
    extra_layouts = []
    for c, r in layouts:
        for _ in range(3):
            c_pert = c + np.random.normal(0, 0.02, c.shape)
            r_pert = r * np.random.uniform(0.8, 1.2, r.shape)
            extra_layouts.append((c_pert, r_pert))
    layouts.extend(extra_layouts)

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        centers_init, radii_init = make_valid(centers_init, radii_init)
        if not is_valid(centers_init, radii_init):
            continue

        x0 = np.hstack([centers_init.flatten(), radii_init])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])

        # Constraints
        cons = []
        
        # 1. Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        for i in range(n):
            def make_bound_constr(idx, dim, lower=True):
                # dim: 0 for x, 1 for y
                if lower:
                    return lambda x: x[2*n + idx] - x[2*n*dim + idx]  # r <= coord -> coord - r >= 0
                else:
                    return lambda x: (1.0 - x[2*n + idx]) - x[2*n + idx] # coord <= 1 - r -> 1 - coord - r >= 0
            
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n+i]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n+i]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n+i]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n+i]})

        # 2. Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_constr(i, j):
                    return lambda x: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n+i] + x[2*n+j])
                cons.append({'type': 'ineq', 'fun': make_dist_constr(i, j)})

        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints=cons,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape(n, 2)
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.95
        best_centers = np.array([[(2 * i + 1) * (0.5/k), (2 * j + 1) * (0.5/k)] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
