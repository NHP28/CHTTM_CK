"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def time_left():
        return time_budget - (time.perf_counter() - start_time)

    def is_valid(centers, radii):
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Boundary check
        if np.any(centers[:, 0] - radii < -1e-11) or np.any(centers[:, 0] + radii > 1 + 1e-11):
            return False
        if np.any(centers[:, 1] - radii < -1e-11) or np.any(centers[:, 1] + radii > 1 + 1e-11):
            return False
        # Overlap check
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, None] + radii[None, :]
        if np.any(dist < min_dist - 1e-11):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii slightly if overlaps exist
        for _ in range(50):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, None] + radii[None, :]
            violations = min_dist - dist
            max_viol = np.max(violations)
            if max_viol <= 1e-11:
                break
            # Scale down all radii or adjust
            radii *= 0.99
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Grid layout with varied sizes
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) >= n:
                    break
                centers.append([(2 * i + 1) * r_base, (2 * j + 1) * r_base])
                # mix sizes
                if (i + j) % 2 == 0:
                    radii.append(r_base * 0.9)
                else:
                    radii.append(r_base * 1.1)
        layouts.append((np.array(centers), np.array(radii)))

        # 2. Hexagonal-like staggered rows
        centers = []
        radii = []
        y = r_base
        row = 0
        while len(centers) < n:
            x_offset = r_base if row % 2 == 1 else 2 * r_base
            x = x_offset
            while x <= 1.0 - r_base and len(centers) < n:
                centers.append([x, y])
                radii.append(r_base * (0.95 + 0.1 * np.random.rand()))
                x += 2 * r_base
            y += r_base * np.sqrt(3)
            row += 1
        # Scale to fit inside [0, 1] x [0, 1]
        centers = np.array(centers)
        radii = np.array(radii)
        if len(centers) == n:
            c_min = centers.min(axis=0) - radii.min()
            c_max = centers.max(axis=0) + radii.min()
            centers = (centers - c_min) / (c_max - c_min + 1e-6) * 0.9 + 0.05
            layouts.append((centers, radii))

        # 3. Random with larger corners
        centers = np.random.uniform(0.15, 0.85, (n, 2))
        radii = np.random.uniform(0.04, 0.09, n)
        # Put big ones in corners
        if n >= 4:
            centers[0] = [0.1, 0.1]; radii[0] = 0.09
            centers[1] = [0.9, 0.1]; radii[1] = 0.09
            centers[2] = [0.1, 0.9]; radii[2] = 0.09
            centers[3] = [0.9, 0.9]; radii[3] = 0.09
        layouts.append((centers, radii))

        # 4. Concentric / ring structure
        centers = []
        radii = []
        centers.append([0.5, 0.5])
        radii.append(0.12)
        remaining = n - 1
        ring = 1
        while remaining > 0:
            num_in_ring = min(remaining, 6 * ring)
            for i in range(num_in_ring):
                angle = 2 * np.pi * i / num_in_ring
                dist = 0.25 * ring
                cx = 0.5 + dist * np.cos(angle)
                cy = 0.5 + dist * np.sin(angle)
                centers.append([cx, cy])
                radii.append(0.08 / ring + 0.04)
            remaining -= num_in_ring
            ring += 1
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        layouts.append((centers, radii))

        return layouts

    def optimize_packing(centers, radii, max_iter=80):
        x0 = np.concatenate([centers.flatten(), radii])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            rs = x[3*n:]
            return -np.sum(rs)

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[3*n:] = -1.0
            return grad

        # Constraints
        # 1. Boundary: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        # 2. Distances: dist(i, j) >= r_i + r_j
        
        def constraints_fun(x):
            cs = x[:2*n].reshape((n, 2))
            rs = x[3*n:]
            
            # Boundary constraints (4*n)
            bnd = []
            for i in range(n):
                xi, yi = cs[i]
                ri = rs[i]
                bnd.extend([xi - ri, 1.0 - xi - ri, yi - ri, 1.0 - yi - ri])
            
            # Pairwise distance constraints (n*(n-1)/2)
            dist_cons = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(cs[i] - cs[j])
                    dist_cons.append(d - (rs[i] + rs[j]))
                    
            return np.concatenate([bnd, dist_cons])

        def constraints_jac(x):
            cs = x[:2*n].reshape((n, 2))
            rs = x[3*n:]
            
            num_bnd = 4 * n
            num_dist = n * (n - 1) // 2
            jac = np.zeros((num_bnd + num_dist, 3 * n))
            
            # Boundary jacobian
            bnd_idx = 0
            for i in range(n):
                xi, yi = cs[i]
                # xi - ri >= 0
                jac[bnd_idx, 2*i] = 1.0
                jac[bnd_idx, 3*n + i] = -1.0
                bnd_idx += 1
                # 1 - xi - ri >= 0
                jac[bnd_idx, 2*i] = -1.0
                jac[bnd_idx, 3*n + i] = -1.0
                bnd_idx += 1
                # yi - ri >= 0
                jac[bnd_idx, 2*i + 1] = 1.0
                jac[bnd_idx, 3*n + i] = -1.0
                bnd_idx += 1
                # 1 - yi - ri >= 0
                jac[bnd_idx, 2*i + 1] = -1.0
                jac[bnd_idx, 3*n + i] = -1.0
                bnd_idx += 1

            # Distance jacobian
            dist_idx = num_bnd
            for i in range(n):
                for j in range(i + 1, n):
                    diff = cs[i] - cs[j]
                    d = np.linalg.norm(diff)
                    if d > 1e-12:
                        unit = diff / d
                    else:
                        unit = np.array([1.0, 0.0])
                    
                    # d - (ri + rj) >= 0
                    # wrt xi, yi
                    jac[dist_idx, 2*i:2*i+2] = unit
                    jac[dist_idx, 2*j:2*j+2] = -unit
                    # wrt ri, rj
                    jac[dist_idx, 3*n + i] = -1.0
                    jac[dist_idx, 3*n + j] = -1.0
                    
                    dist_idx += 1
                    
            return jac

        # Bounds for variables: centers in [0, 1], radii in [0.005, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.5)] * n

        cons = {'type': 'ineq', 'fun': constraints_fun, 'jac': constraints_jac}

        res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=cons, 
                       bounds=bounds, options={'maxiter': max_iter, 'ftol': 1e-6})
        
        opt_centers = res.x[:2*n].reshape((n, 2))
        opt_radii = res.x[3*n:]
        return opt_centers, opt_radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Also add perturbed variants of simple grids and layouts
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    centers_grid = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_base * 0.95)
    layouts.append((centers_grid, radii_grid))

    for centers, radii in layouts:
        if time_left() < 0.3:
            break
        centers, radii = make_valid(centers, radii)
        try:
            opt_c, opt_r = optimize_packing(centers, radii, max_iter=60)
            opt_c, opt_r = make_valid(opt_c, opt_r)
            if is_valid(opt_c, opt_r):
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_r
        except Exception:
            continue

    # Keep optimizing with perturbations until time runs out
    while time_left() > 0.4:
        if best_centers is None:
            break
        # Perturb best solution slightly
        pert_c = best_centers + np.random.normal(0, 0.02, best_centers.shape)
        pert_r = best_radii * np.random.uniform(0.95, 1.05, best_radii.shape)
        pert_c, pert_r = make_valid(pert_c, pert_r)
        try:
            opt_c, opt_r = optimize_packing(pert_c, pert_r, max_iter=40)
            opt_c, opt_r = make_valid(opt_c, opt_r)
            if is_valid(opt_c, opt_r):
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_r
        except Exception:
            break

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to simple valid grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.48 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
