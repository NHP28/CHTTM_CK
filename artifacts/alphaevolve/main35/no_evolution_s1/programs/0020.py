"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        tol = 1e-9
        # Boundary check
        if np.any(radii <= 0): return False
        if np.any(centers - radii < -tol) or np.any(centers + radii > 1 + tol): return False
        # Overlap check
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - tol): return False
        return True

    def clean_packing(centers, radii):
        # Enforce exact bounds and non-overlap by minor shrinking
        # First fix boundaries
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1 - centers[:, 1])
        radii = np.maximum(radii, 1e-6)
        
        # Iteratively fix overlaps
        for _ in range(50):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, None] + radii[None, :]
            violation = r_sum - dist
            max_viol = np.max(violation)
            if max_viol < 1e-9:
                break
            # Reduce radii of overlapping pairs
            i, j = np.unravel_index(np.argmax(violation), violation.shape)
            if max_viol > 0:
                shrink = max_viol * 0.51
                radii[i] -= shrink * 0.5
                radii[j] -= shrink * 0.5
                radii = np.maximum(radii, 1e-6)
        return centers, radii

    def optimize_layout(init_centers, init_radii):
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        def objective(x):
            return -np.sum(x[2*n:])

        def objective_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: r <= x <= 1-r => x - r >= 0, 1 - r - x >= 0
        for i in range(n):
            def make_bound_ineq(idx, dim, sign):
                # sign +1: x_i - r_i >= 0 => val >= 0
                # sign -1: 1 - r_i - x_i >= 0 => val >= 0
                if sign == 1:
                    return lambda x: x[idx] * (1 if dim==0 else 1) - x[2*n + i]
                else:
                    return lambda x: 1.0 - x[2*n + i] - x[idx]
            
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1 - x[n + i] - x[2*n + i]})
            # r_i >= 1e-4
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-4})

        # Pairwise distance constraints: dist(i, j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_ineq(i, j):
                    return lambda x: np.sqrt((x[i] - x[j])**2 + (x[n + i] - x[n + j])**2) - (x[2*n + i] + x[2*n + j])
                constraints.append({'type': 'ineq', 'fun': make_dist_ineq(i, j)})

        # Run SLSQP with short maxiter to respect time budget
        res = minimize(objective, x0, method='SLSQP', jac=objective_jac, constraints=constraints,
                       options={'maxiter': 120, 'ftol': 1e-7})
        
        if res.success or res.fun < 0:
            opt_x = res.x
            centers = np.column_stack([opt_x[:n], opt_x[n:2*n]])
            radii = opt_x[2*n:]
            centers, radii = clean_packing(centers, radii)
            if is_valid(centers, radii):
                return centers, radii, np.sum(radii)
        
        return None, None, -1.0

    # Generate diverse starting candidates
    candidates = []
    
    # 1. Regular grid with varied radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    centers_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_base)
    candidates.append((centers_grid, radii_grid))

    # 2. Concentric / Ring layout
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r_ring = 0.35
    centers_ring = np.column_shop if False else np.column_stack([0.5 + r_ring * np.cos(angles), 0.5 + r_ring * np.sin(angles)])
    # put one in center
    if n > 0:
        centers_ring[0] = [0.5, 0.5]
    radii_ring = np.full(n, 0.08)
    candidates.append((centers_ring, radii_ring))

    # 3. Random valid-ish layouts with larger corners
    np.random.seed(42)
    for _ in range(5):
        c = np.random.uniform(0.15, 0.85, size=(n, 2))
        # push some to corners
        if n >= 4:
            c[0] = [0.1, 0.1]
            c[1] = [0.9, 0.1]
            c[2] = [0.1, 0.9]
            c[3] = [0.9, 0.9]
        rad = np.random.uniform(0.03, 0.08, size=n)
        candidates.append((c, rad))

    best_score = -1.0
    best_centers, best_radii = centers_grid, radii_grid

    # Fallback valid packing
    fallback_centers, fallback_radii = clean_packing(centers_grid, radii_grid)
    best_score = np.sum(fallback_radii)
    best_centers, best_radii = fallback_centers, fallback_radii

    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
        c_clean, r_clean = clean_packing(c_init, r_init)
        if not is_valid(c_clean, r_clean):
            continue
        
        opt_c, opt_r, score = optimize_layout(c_clean, r_clean)
        if score > best_score and opt_c is not None:
            best_score = score
            best_centers, best_radii = opt_c, opt_r

    # Final safeguard check
    if not is_valid(best_centers, best_radii):
        best_centers, best_radii = clean_packing(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
