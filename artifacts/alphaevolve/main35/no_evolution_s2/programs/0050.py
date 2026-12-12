"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def check_time():
        return time.perf_counter() - start_time >= 0.9 * time_budget

    def validate_and_fix(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Iterative constraint enforcement for overlaps and boundaries
        for _ in range(30):
            changed = False
            for i in range(n):
                # boundary
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                if radii[i] < 1e-6:
                    radii[i] = 1e-6
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if d < req:
                        if d < 1e-8:
                            dir_vec = np.random.randn(2)
                            dir_vec /= np.linalg.norm(dir_vec)
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        excess = req - d
                        # shift both
                        centers[i] -= 0.5 * excess * dir_vec
                        centers[j] += 0.5 * excess * dir_vec
                        changed = True
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not changed:
                break
        return centers, radii

    def optimize_layout(init_centers, init_radii):
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
        
        def jac_objective(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        # 1. Non-overlap: dist(i, j) >= r_i + r_j => (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        num_pairs = n * (n - 1) // 2
        
        def constraints_func(x):
            c = np.zeros(num_pairs + 4 * n)
            centers = x[:2*n].reshape((n, 2))
            radii = x[2*n:]
            
            idx = 0
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = np.sum((centers[i] - centers[j])**2)
                    req = radii[i] + radii[j]
                    c[idx] = dist_sq - req**2
                    idx += 1
            
            # Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
            for i in range(n):
                xi, yi, ri = centers[i, 0], centers[i, 1], radii[i]
                c[idx] = xi - ri
                c[idx+1] = 1.0 - ri - xi
                c[idx+2] = yi - ri
                c[idx+3] = 1.0 - ri - yi
                idx += 4
            return c

        def constraints_jac(x):
            centers = x[:2*n].reshape((n, 2))
            radii = x[2*n:]
            
            jac = np.zeros((num_pairs + 4 * n, 3 * n))
            idx = 0
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    req = radii[i] + radii[j]
                    # d/d(xi)
                    jac[idx, 2*i] = 2 * diff[0]
                    jac[idx, 2*i+1] = 2 * diff[1]
                    # d/d(xj)
                    jac[idx, 2*j] = -2 * diff[0]
                    jac[idx, 2*j+1] = -2 * diff[1]
                    # d/d(ri)
                    jac[idx, 2*n + i] = -2 * req
                    # d/d(rj)
                    jac[idx, 2*n + j] = -2 * req
                    idx += 1
            
            for i in range(n):
                # xi - ri >= 0
                jac[idx, 2*i] = 1.0
                jac[idx, 2*n + i] = -1.0
                # 1 - ri - xi >= 0
                jac[idx+1, 2*i] = -1.0
                jac[idx+1, 2*n + i] = -1.0
                # yi - ri >= 0
                jac[idx+2, 2*i+1] = 1.0
                jac[idx+2, 2*n + i] = -1.0
                # 1 - ri - yi >= 0
                jac[idx+3, 2*i+1] = -1.0
                jac[idx+3, 2*n + i] = -1.0
                idx += 4
            return jac

        # Bounds: radii > 0, centers in [0, 1]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        # Ensure initial guess is valid for inequality constraints
        init_centers, init_radii = validate_and_fix(init_centers.copy(), init_radii.copy())
        x0 = np.concatenate([init_centers.flatten(), init_radii])

        res = minimize(
            objective,
            x0,
            method='SLSQP',
            jac=jac_objective,
            constraints={'type': 'ineq', 'fun': constraints_func, 'jac': constraints_jac},
            bounds=bounds,
            options={'maxiter': 150, 'ftol': 1e-7}
        )

        if res.success or res.fun < objective(x0):
            opt_centers = res.x[:2*n].reshape((n, 2))
            opt_radii = res.x[2*n:]
            opt_centers, opt_radii = validate_and_fix(opt_centers, opt_radii)
            return opt_centers, opt_radii, -objective(res.x)
        else:
            return init_centers, init_radii, np.sum(init_radii)

    # Generate candidate initial layouts
    candidates = []

    # Layout 1: Hexagonal-like staggered rows
    def get_hex_layout():
        centers = []
        radii = []
        rows = 5
        cols = 6
        r = 0.08
        for r_idx in range(rows):
            y = 0.1 + r_idx * 0.2
            offset = 0.05 if r_idx % 2 == 1 else 0.0
            for c_idx in range(cols):
                x = 0.1 + c_idx * 0.18 + offset
                if x + r <= 1.0 and y + r <= 1.0 and len(centers) < n:
                    centers.append([x, y])
                    radii.append(r)
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.05)
        return np.array(centers[:n]), np.array(radii[:n])

    # Layout 2: Concentric rings + center
    def get_ring_layout():
        centers = [[0.5, 0.5]]
        radii = [0.12]
        # Inner ring
        for i in range(6):
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.22 * np.cos(angle), 0.5 + 0.22 * np.sin(angle)])
            radii.append(0.09)
        # Outer ring / corners
        for i in range(12):
            angle = i * 2 * np.pi / 12 + 0.2
            centers.append([0.5 + 0.40 * np.cos(angle), 0.5 + 0.40 * np.sin(angle)])
            radii.append(0.07)
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii.append(0.04)
        return np.array(centers[:n]), np.array(radii[:n])

    # Layout 3: Corner & edge biased + center packing
    def get_corner_layout():
        centers = [
            [0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85],
            [0.5, 0.15], [0.5, 0.85], [0.15, 0.5], [0.85, 0.5],
            [0.5, 0.5]
        ]
        radii = [0.13, 0.13, 0.13, 0.13, 0.11, 0.11, 0.11, 0.11, 0.14]
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.06)
        return np.array(centers[:n]), np.array(radii[:n])

    candidates.extend([get_hex_layout(), get_ring_layout(), get_corner_layout()])

    best_centers = None
    best_radii = None
    max_score = -1.0

    for init_c, init_r in candidates:
        if check_time():
            break
        c, r, score = optimize_layout(init_c, init_r)
        if score > max_score:
            max_score = score
            best_centers = c
            best_radii = r

    # Perturbation loop using remaining time budget
    while not check_time():
        if best_centers is None:
            break
        # Perturb best solution slightly
        pert_c = best_centers + np.random.normal(0, 0.02, best_centers.shape)
        pert_r = best_radii * np.random.uniform(0.9, 1.1, best_radii.shape)
        c, r, score = optimize_layout(pert_c, pert_r)
        if score > max_score:
            max_score = score
            best_centers = c
            best_radii = r

    if best_centers is None:
        return get_hex_layout()

    # Final safety validation to ensure strict validity
    best_centers, best_radii = validate_and_fix(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
