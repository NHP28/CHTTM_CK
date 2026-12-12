"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-ish packing
        # Try different aspect ratios for rows
        for rows in range(3, int(np.sqrt(n)) + 3):
            cols = int(np.ceil(n / rows))
            centers = []
            for i in range(rows):
                for j in range(cols):
                    if len(centers) >= n:
                        break
                    x = (j + 0.5 + (0.5 if i % 2 == 1 else 0.0)) / (cols + 0.5)
                    y = (i + 0.5) / rows
                    centers.append([x, y])
            if len(centers) == n:
                centers = np.clip(centers, 0.1, 0.9)
                # Guess radii
                radii = np.full(n, 0.03)
                layouts.append((np.array(centers), radii))
        
        # Layout 2: Concentric circles + center
        centers = [[0.5, 0.5]]
        radii = [0.1]
        remaining = n - 1
        r_ring = 0.3
        num_ring = min(remaining, 8)
        for i in range(num_ring):
            angle = 2 * np.pi * i / num_ring
            centers.append([0.5 + r_ring * np.cos(angle), 0.5 + r_ring * np.sin(angle)])
            radii.append(0.06)
        remaining -= num_ring
        
        r_ring2 = 0.42
        while remaining > 0:
            num_ring2 = min(remaining, 16)
            for i in range(num_ring2):
                angle = 2 * np.pi * i / num_ring2 + 0.1
                centers.append([0.5 + r_ring2 * np.cos(angle), 0.5 + r_ring2 * np.sin(angle)])
                radii.append(0.04)
            remaining -= num_ring2
            r_ring2 += 0.08
            
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        centers = np.clip(centers, 0.05, 0.95)
        layouts.append((centers, radii))
        
        # Layout 3: Random valid sparse layout with small jitter
        np.random.seed(42)
        grid_dim = int(np.ceil(np.sqrt(n)))
        centers = []
        for i in range(grid_dim):
            for j in range(grid_dim):
                if len(centers) < n:
                    centers.append([(i + 0.5) / grid_dim, (j + 0.5) / grid_dim])
        centers = np.array(centers[:n])
        centers += np.random.uniform(-0.02, 0.02, centers.shape)
        centers = np.clip(centers, 0.08, 0.92)
        radii = np.full(n, 0.04)
        layouts.append((centers, radii))
        
        return layouts

    def optimize_layout(init_centers, init_radii, time_limit):
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Constraints:
        # 1. Containment: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i  =>  x_i - r_i >= 0, 1 - x_i - r_i >= 0
        # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j  =>  dist^2 - (r_i + r_j)^2 >= 0
        
        def constraint_func(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            
            consts = []
            # Containment
            for i in range(n):
                consts.append(c[i, 0] - r[i])
                consts.append(1.0 - c[i, 0] - r[i])
                consts.append(c[i, 1] - r[i])
                consts.append(1.0 - c[i, 1] - r[i])
                consts.append(r[i] - 0.001) # min radius
                
            # Non-overlap
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = np.sum((c[i] - c[j])**2)
                    min_dist = r[i] + r[j]
                    consts.append(dist_sq - min_dist**2)
                    
            return np.array(consts)

        def objective(x):
            return -np.sum(x[2*n:])

        # Set bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.001, 0.5)) # r

        # Make sure initial guess satisfies bounds and minimum distance roughly
        x0_opt = np.clip(x0, 0.001, 0.999)
        for i in range(n):
            x0_opt[2*n + i] = np.clip(x0_opt[2*n + i], 0.01, 0.1)

        try:
            res = minimize(
                objective,
                x0_opt,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraint_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c = res.x[:2*n].reshape((n, 2))
                r = res.x[2*n:]
                return c, r, -res.fun
        except Exception:
            pass
        return None

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts(n)
    
    # Try initial layouts first
    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.9:
            break
        res = optimize_layout(centers, radii, time_budget)
        if res is not None:
            c, r, score = res
            if score > best_score:
                best_score = score
                best_centers = c
                best_radii = r

    # If no layout succeeded, fallback to a simple valid one
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(i + 0.5) / k, (j + 0.5) / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        return centers, radii

    # Refine and perturb best layout until time runs out
    while time.perf_counter() - start_time < time_budget * 0.85:
        np.random.seed()
        noise_c = np.random.normal(0, 0.01, best_centers.shape)
        noise_r = np.random.normal(0, 0.002, best_radii.shape)
        
        new_c = np.clip(best_centers + noise_c, 0.01, 0.99)
        new_r = np.clip(best_radii + noise_r, 0.01, 0.4)
        
        res = optimize_layout(new_c, new_r, time_budget)
        if res is not None:
            c, r, score = res
            if score > best_score:
                best_score = score
                best_centers = c
                best_radii = r

    # Final post-processing to guarantee strict validity with tolerance 1e-9
    # Slightly shrink radii and push centers if needed to satisfy constraints strictly
    centers = best_centers.copy()
    radii = best_radii.copy() * 0.99999
    
    # Ensure all constraints strictly hold
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])

    for _ in range(3):
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                min_r = radii[i] + radii[j]
                if dist < min_r:
                    # shrink both radii slightly
                    factor = dist / min_r * 0.999999
                    radii[i] *= factor
                    radii[e := j] *= factor # fix typo usage
                    
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
