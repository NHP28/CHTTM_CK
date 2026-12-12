"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout(n, seed=0):
        rng = np.random.default_rng(seed)
        # Try a few different heuristic layouts
        choice = rng.integers(0, 4)
        if choice == 0:
            # Hexagonal-ish grid
            cols = int(np.ceil(np.sqrt(n)))
            rows = int(np.ceil(n / cols))
            xs = np.linspace(0.1, 0.9, cols)
            ys = np.linspace(0.1, 0.9, rows)
            xx, yy = np.meshgrid(xs, ys)
            centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
            # Add some jitter and varying sizes
            centers += rng.normal(0, 0.02, centers.shape)
            radii = rng.uniform(0.05, 0.15, n)
        elif choice == 1:
            # Concentric / ring + center
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            r_dist = rng.uniform(0.2, 0.4, n)
            centers = np.column_stack([0.5 + r_dist * np.cos(angles), 0.5 + r_dist * np.sin(angles)])
            centers[0] = [0.5, 0.5]
            radii = rng.uniform(0.04, 0.12, n)
        elif choice == 2:
            # Corner biased
            centers = rng.uniform(0.15, 0.85, (n, 2))
            # Force some near corners
            if n >= 4:
                centers[0] = [0.1, 0.1]
                centers[1] = [0.9, 0.1]
                centers[2] = [0.1, 0.9]
                centers[3] = [0.9, 0.9]
            radii = rng.uniform(0.05, 0.15, n)
        else:
            # Random uniform
            centers = rng.uniform(0.2, 0.8, (n, 2))
            radii = rng.uniform(0.05, 0.15, n)
            
        # Clip centers so radii fit roughly
        radii = np.clip(radii, 0.02, 0.4)
        for i in range(n):
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            
        return centers, radii

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.ravel(), radii])

    def vector_to_pack(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    # Objective: maximize sum of radii -> minimize negative sum of radii
    def objective(x):
        radii = x[2*n:]
        return -np.sum(radii)

    def obj_grad(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    # Constraints:
    # 1. Containment: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
    #    -> x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
    # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
    #    -> dist^2(c_i, c_j) - (r_i + r_j)^2 >= 0
    
    def constraint_fun(x):
        centers, radii = vector_to_pack(x)
        cons = []
        # Containment constraints (4 per circle)
        for i in range(n):
            xi, yi = centers[i]
            ri = radii[i]
            cons.append(xi - ri)
            cons.append(1.0 - xi - ri)
            cons.append(yi - ri)
            cons.append(1.0 - yi - ri)
            cons.append(ri - 1e-4) # min radius
            
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist_sq = dx*dx + dy*dy
                min_dist = radii[i] + radii[j]
                cons.append(dist_sq - min_dist*min_dist)
                
        return np.array(cons)

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Fallback valid packing
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.45 / k
    fallback_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r_init * 0.9)
    best_centers = fallback_centers
    best_radii = fallback_radii
    best_score = np.sum(best_radii)

    # Optimization loop with multiple restarts
    seed = 42
    while time.perf_counter() - start_time < time_budget * 0.85:
        if seed - 42 > 15:
            break
        c_init, r_init = generate_initial_layout(n, seed=seed)
        seed += 1
        
        x0 = pack_to_vector(c_init, r_init)
        
        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r
            
        nlc = scipy.optimize.NonlinearConstraint(constraint_fun, 0.0, np.inf)
        
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=nlc,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6, 'disp': False}
            )
            
            if res.success or res.status in [3, 4]: # 3/4 are iteration limit / precision warnings which might still be valid
                centers_opt, radii_opt = vector_to_pack(res.x)
                # Verify validity strictly
                valid = True
                score = np.sum(radii_opt)
                
                # Check containment
                for i in range(n):
                    xi, yi = centers_opt[i]
                    ri = radii_opt[i]
                    if ri <= 0 or xi - ri < -1e-9 or xi + ri > 1.0 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1.0 + 1e-9:
                        valid = False
                        break
                
                # Check overlaps
                if valid:
                    for i in range(n):
                        for j in range(i + 1, n):
                            dist = np.hypot(centers_opt[i, 0] - centers_opt[j, 0], centers_opt[i, 1] - centers_opt[j, 1])
                            if dist < radii_opt[i] + radii_opt[j] - 1e-9:
                                valid = False
                                break
                        if not valid:
                            break
                            
                if valid and score > best_score:
                    best_score = score
                    best_centers = centers_opt
                    best_radii = radii_opt
        except Exception:
            continue

    # Final post-processing to guarantee absolute validity (push radii slightly smaller if needed)
    centers = best_centers
    radii = best_radii.copy()
    
    for _ in range(3):
        # Fix containment exactly
        for i in range(n):
            xi, yi = centers[i]
            ri = radii[i]
            radii[i] = min(ri, xi, 1.0 - xi, yi, 1.0 - yi)
        # Fix overlaps exactly
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                sum_r = radii[i] + radii[j]
                if dist < sum_r:
                    factor = dist / sum_r
                    radii[i] *= factor * 0.999999
                    radii[j] *= factor * 0.999999

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
