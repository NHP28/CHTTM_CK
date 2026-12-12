"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Regular grid
        k = int(np.ceil(np.sqrt(n)))
        r_grid = 0.5 / k
        centers_grid = np.array([[(2 * i + 1) * r_grid, (2 * j + 1) * r_grid] for i in range(k) for j in range(k)][:n])
        radii_grid = np.full(n, r_grid * 0.95)
        layouts.append((centers_grid, radii_grid))
        
        # 2. Variable radii layout (larger corners/center, smaller elsewhere)
        centers_var = centers_grid.copy()
        radii_var = np.full(n, r_grid * 0.9)
        for i in range(n):
            x, y = centers_var[i]
            # Corner bonus
            dist_center = np.sqrt((x - 0.5)**2 + (y - 0.5)**2)
            radii_var[i] = max(0.02, r_grid * (1.2 - 0.5 * dist_center))
        layouts.append((centers_var, radii_var))
        
        # 3. Hexagonal-like perturbation
        centers_hex = centers_grid.copy()
        for i in range(n):
            if i % 2 == 1:
                centers_hex[i, 0] += r_grid * 0.5
        # Clip to valid bounds
        for i in range(n):
            r = radii_grid[i]
            centers_hex[i, 0] = np.clip(centers_hex[i, 0], r, 1.0 - r)
            centers_hex[i, 1] = np.clip(centers_hex[i, 1], r, 1.0 - r)
        layouts.append((centers_hex, radii_grid.copy()))
        
        # 4. Random jittered layout
        np.random.seed(42)
        centers_rand = np.random.uniform(0.2, 0.8, (n, 2))
        radii_rand = np.full(n, 0.03)
        layouts.append((centers_rand, radii_rand))
        
        return layouts

    def pack_to_vars(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vars_to_pack(x, n):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    def optimize_layout(centers, radii, max_iter=100):
        x0 = pack_to_vars(centers, radii)
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            _, r = vars_to_pack(x, n)
            return -np.sum(r)

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        constraints = []
        
        # Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0
        def bound_cons(x):
            c, r = vars_to_pack(x, n)
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - r[i] - c[i, 0])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - r[i] - c[i, 1])
                res.append(r[i] - 1e-5) # minimum radius
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': bound_cons})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        def overlap_cons(x):
            c, r = vars_to_pack(x, n)
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.sqrt(np.sum((c[i] - c[j])**2))
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': overlap_cons})

        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', jac=obj_grad,
                constraints=constraints,
                options={'maxiter': max_iter, 'ftol': 1e-6}
            )
            if res.success or res.fun < -1e-3:
                opt_c, opt_r = vars_to_pack(res.x, n)
                return opt_c, opt_r
        except Exception:
            pass
        return centers, radii

    def make_valid(centers, radii):
        # Safely scale down radii to strictly satisfy all constraints
        n = len(radii)
        # Ensure positive radii
        radii = np.maximum(radii, 1e-5)
        
        # Check boundary
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            
        # Check pairwise distances
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                sum_r = radii[i] + radii[j]
                if dist < sum_r and sum_r > 0:
                    scale = dist / sum_r * 0.999999
                    radii[i] *= scale
                    radii[i] = max(radii[i], 1e-5)
                    radii[j] *= scale
                    radii[j] = max(radii[j], 1e-5)
                    
        # Final boundary clip
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
            
        return centers, radii

    layouts = generate_initial_layouts(n)
    best_packing = None
    best_score = -1.0

    # Try optimizing each layout
    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        opt_c, opt_r = optimize_layout(centers, radii, max_iter=80)
        opt_c, opt_r = make_valid(opt_c, opt_r)
        score = np.sum(opt_r)
        if score > best_score:
            best_score = score
            best_packing = (opt_c, opt_r)

    # If time permits, perturb the best found and optimize again
    while time.perf_counter() - start_time < time_budget * 0.9:
        if best_packing is None:
            break
        c_pert = best_packing[0] + np.random.normal(0, 0.005, size=best_packing[0].shape)
        r_pert = best_packing[1] * 0.98
        opt_c, opt_r = optimize_layout(c_pert, r_pert, max_iter=50)
        opt_c, opt_r = make_valid(opt_c, opt_r)
        score = np.sum(opt_r)
        if score > best_score:
            best_score = score
            best_packing = (opt_c, opt_r)

    if best_packing is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_packing = make_valid(centers, radii)

    return best_packing[0], best_packing[1]
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
