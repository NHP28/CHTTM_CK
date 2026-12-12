"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def get_initial_guess(n):
        # Generate diverse initial layouts
        layout_type = np.random.randint(0, 4)
        if layout_type == 0:
            # Random centers with power-law radii
            centers = np.random.uniform(0.15, 0.85, size=(n, 2))
            radii = np.random.uniform(0.03, 0.12, size=(n,))
        elif layout_type == 1:
            # Hexagonal-ish grid with variable radii
            k = int(np.ceil(np.sqrt(n)))
            pts = []
            for i in range(k):
                for j in range(k):
                    dx = 0.03 * np.random.randn()
                    dy = 0.03 * np.random.randn()
                    x = (i + 0.5) / k + dx
                    y = (j + 0.5) / k + dy
                    pts.append([np.clip(x, 0.1, 0.9), np.clip(y, 0.1, 0.9)])
            centers = np.array(pts[:n])
            radii = np.full(n, 0.5 / k * np.random.uniform(0.8, 1.2, size=(n,)))
        elif layout_type == 2:
            # Corner and edge heavy layout
            centers = []
            # 4 corners
            centers.extend([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]])
            # 4 edges
            centers.extend([[0.5, 0.15], [0.5, 0.85], [0.15, 0.5], [0.85, 0.5]])
            # Interior
            while len(centers) < n:
                centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            centers = np.array(centers[:n])
            radii = np.random.uniform(0.04, 0.1, size=(n,))
        else:
            # Concentric rings / random uniform
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            r_dist = np.random.uniform(0.2, 0.4, size=n)
            centers = np.stack([0.5 + r_dist * np.cos(angles), 0.5 + r_dist * np.sin(angles)], axis=1)
            centers = np.clip(centers, 0.1, 0.9)
            radii = np.random.uniform(0.04, 0.1, size=(n,))
            
        # Ensure minimum feasible radii to start
        radii = np.clip(radii, 0.01, 0.25)
        return np.concatenate([centers.flatten(), radii])

    def objective(x):
        # We want to maximize sum of radii, so minimize negative sum
        radii = x[2*n:]
        return -np.sum(radii)

    def obj_grad(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    # Constraints
    # 1. Box constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
    # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0, etc.
    def box_constraints(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        res = []
        for i in range(n):
            xi, yi = centers[i]
            ri = radii[i]
            res.append(xi - ri)
            res.append(1.0 - ri - xi)
            res.append(yi - ri)
            res.append(1.0 - ri - yi)
            res.append(ri - 0.001)  # min radius
        return np.array(res)

    # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
    # Equivalent to: (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
    def overlap_indices():
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))
        return pairs

    pairs = overlap_indices()
    num_pairs = len(pairs)

    def overlap_constraints(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        res = np.zeros(num_pairs)
        for idx, (i, j) in enumerate(pairs):
            dx = centers[i, 0] - centers[j, 0]
            dy = centers[i, 1] - centers[j, 1]
            dist_sq = dx*dx + dy*dy
            r_sum = radii[i] + radii[j]
            res[idx] = dist_sq - r_sum * r_sum
        return res

    # Analytic Jacobian for constraints
    def constraints_jacobian(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # Box constraint jacobian: 5 per particle -> 5n rows, 3n cols
        box_jac = np.zeros((5 * n, 3 * n))
        for i in range(n):
            xi, yi = centers[i]
            ri = radii[i]
            # xi - ri >= 0
            box_jac[5*i + 0, 2*i] = 1.0
            box_jac[5*i + 0, 2*n + i] = -1.0
            # 1 - ri - xi >= 0
            box_jac[5*i + 1, 2*i] = -1.0
            box_jac[5*i + 1, 2*n + i] = -1.0
            # yi - ri >= 0
            box_jac[5*i + 2, 2*i + 1] = 1.0
            box_jac[5*i + 2, 2*n + i] = -1.0
            # 1 - ri - yi >= 0
            box_jac[5*i + 3, 2*i + 1] = -1.0
            box_jac[5*i + 3, 2*n + i] = -1.0
            # ri - 0.001 >= 0
            box_jac[5*i + 4, 2*n + i] = 1.0

        # Overlap constraint jacobian: num_pairs rows, 3n cols
        overlap_jac = np.zeros((num_pairs, 3 * n))
        for idx, (i, j) in enumerate(pairs):
            xi, yi = centers[i]
            xj, yj = centers[j]
            ri = radii[i]
            rj = radii[j]
            dx = xi - xj
            dy = yi - yj
            
            # wrt xi, yi
            overlap_jac[idx, 2*i] = 2 * dx
            overlap_jac[idx, 2*i + 1] = 2 * dy
            # wrt xj, yj
            overlap_jac[idx, 2*j] = -2 * dx
            overlap_jac[idx, 2*j + 1] = -2 * dy
            # wrt ri, rj
            r_sum = ri + rj
            overlap_jac[idx, 2*n + i] = -2 * r_sum
            overlap_jac[idx, 2*n + j] = -2 * r_sum

        return np.vstack([box_jac, overlap_jac])

    cons = [
        {'type': 'ineq', 'fun': box_constraints},
        {'type': 'ineq', 'fun': overlap_constraints}
    ]

    # Bounds: coordinates between 0 and 1, radii between 0.001 and 0.5
    bounds = []
    for i in range(n):
        bounds.append((0.0, 1.0)) # x
        bounds.append((0.0, 1.0)) # y
    for i in range(n):
        bounds.append((0.001, 0.5)) # r

    # Run optimization multiple times within the time budget
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        x0 = get_initial_guess(n)
        
        # Quick feasibility repair on x0
        centers = x0[:2*n].reshape((n, 2))
        radii = x0[2*n:]
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        x0[:2*n] = centers.flatten()

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=cons,
                bounds=bounds,
                options={'maxiter': 250, 'ftol': 1e-6, 'disp': False}
            )
            
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    # Validate strictly
                    sol_centers = res.x[:2*n].reshape((n, 2))
                    sol_radii = res.x[2*n:]
                    
                    # Check validity with tolerance
                    valid = True
                    for i in range(n):
                        xi, yi = sol_centers[i]
                        ri = sol_radii[i]
                        if ri <= 0 or xi - ri < -1e-9 or xi + ri > 1.0 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1.0 + 1e-9:
                            valid = False
                            break
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                dist = np.linalg.norm(sol_centers[i] - sol_centers[j])
                                if dist < sol_radii[i] + sol_radii[j] - 1e-9:
                                    valid = False
                                    break
                            if not valid:
                                break
                    
                    if valid:
                        best_score = score
                        best_packing = (sol_centers.copy(), sol_radii.copy())
        except Exception:
            pass
        
        attempts += 1
        if attempts > 15:
            break

    # Fallback if no optimization succeeded
    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_packing = (centers, radii)

    # Final post-processing: slightly shrink and push outward to ensure absolute validity
    centers, radii = best_packing
    radii *= 0.99999
    for i in range(n):
        centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
        centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
