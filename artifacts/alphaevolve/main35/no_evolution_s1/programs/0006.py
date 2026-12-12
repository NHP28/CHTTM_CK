"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial diverse seeds
    def get_initial_guess(seed_type):
        np.random.seed(seed_type)
        if seed_type == 0:
            # Hexagonal-ish grid with varied sizes
            k = int(np.ceil(np.sqrt(n)))
            xs = np.linspace(0.1, 0.9, k)
            ys = np.linspace(0.1, 0.9, k)
            xx, yy = np.meshgrid(xs, ys)
            coords = np.column_stack([xx.ravel(), yy.ravel()])[:n]
            # Add some jitter
            coords += np.random.normal(0, 0.02, coords.shape)
            coords = np.clip(coords, 0.1, 0.9)
            radii = np.random.uniform(0.05, 0.12, n)
        elif seed_type == 1:
            # Concentric rings / random clustered
            angles = np.linspace(0, 2*np.pi, n, endpoint=False)
            r_dist = np.random.uniform(0.1, 0.4, n)
            coords = np.column_stack([0.5 + r_dist * np.cos(angles), 0.5 + r_dist * np.sin(angles)])
            radii = np.random.uniform(0.04, 0.15, n)
        else:
            # Pure random inside safe box
            coords = np.random.uniform(0.15, 0.85, (n, 2))
            radii = np.random.uniform(0.05, 0.12, n)
        
        # Ensure initial feasibility (approximate)
        x = np.zeros(3 * n)
        x[0::3] = coords[:, 0]
        x[1::3] = coords[:, 1]
        x[2::3] = radii
        return x

    best_val = -1.0
    best_centers = None
    best_radii = None

    # Bounds for x, y, r
    bounds = []
    for _ in range(n):
        bounds.extend([(0.0, 1.0), (0.0, 1.0), (1e-4, 0.5)])

    # Constraints: containment and non-overlap
    # Containment: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
    # Non-overlap: dist(i, j) >= r_i + r_j -> dist^2 >= (r_i + r_j)^2
    
    # We can precompute pairs for overlap constraints
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    num_pairs = len(pairs)

    def constraint_fun(x):
        res = np.empty(4 * n + num_pairs)
        # Containment
        for i in range(n):
            xi, yi, ri = x[3*i], x[3*i+1], x[3*i+2]
            res[4*i]   = xi - ri
            res[4*i+1] = 1.0 - xi - ri
            res[4*i+2] = yi - ri
            res[4*i+3] = 1.0 - yi - ri
        # Overlaps
        for idx, (i, j) in enumerate(pairs):
            xi, yi, ri = x[3*i], x[3*i+1], x[3*i+2]
            xj, yj, rj = x[3*j], x[3*j+1], x[3*j+2]
            dx = xi - xj
            dy = yi - yj
            res[4*n + idx] = np.sqrt(dx*dx + dy*dy) - (ri + rj)
        return res

    def constraint_jac(x):
        jac = np.zeros((4 * n + num_pairs, 3 * n))
        for i in range(n):
            # xi - ri >= 0 -> jac: [1, 0, -1] at i
            jac[4*i, 3*i]     = 1.0
            jac[4*i, 3*i+2]   = -1.0
            # 1 - xi - ri >= 0 -> jac: [-1, 0, -1]
            jac[4*i+1, 3*i]   = -1.0
            jac[4*i+1, 3*i+2] = -1.0
            # yi - ri >= 0
            jac[4*i+2, 3*i+1] = 1.0
            jac[4*i+2, 3*i+2] = -1.0
            # 1 - yi - ri >= 0
            jac[4*i+3, 3*i+1] = -1.0
            jac[4*i+3, 3*i+2] = -1.0

        for idx, (i, j) in enumerate(pairs):
            xi, yi, ri = x[3*i], x[3*i+1], x[3*i+2]
            xj, yj, rj = x[3*j], x[3*j+1], x[3*j+2]
            dx = xi - xj
            dy = yi - yj
            dist = np.sqrt(dx*dx + dy*dy)
            if dist < 1e-12:
                dist = 1e-12
            ddx = dx / dist
            ddy = dy / dist
            
            row = 4 * n + idx
            # w = dist - (ri + rj) >= 0
            # dw/dxi = ddx, dw/dyi = ddy, dw/dri = -1
            # dw/dxj = -ddx, dw/dyj = -ddy, dw/drj = -1
            jac[row, 3*i]     = ddx
            jac[row, 3*i+1]   = ddy
            jac[row, 3*i+2]   = -1.0
            jac[row, 3*j]     = -ddx
            jac[row, 3*j+1]   = -ddy
            jac[row, 3*j+2]   = -1.0
        return jac

    def objective(x):
        # Maximize sum of radii -> minimize negative sum of radii
        return -np.sum(x[2::3])

    def objective_jac(x):
        jac = np.zeros(3 * n)
        jac[2::3] = -1.0
        return jac

    cons = {'type': 'ineq', 'fun': constraint_fun, 'jac': constraint_jac}

    attempt = 0
    while time.perf_counter() - start_time < time_budget - 0.3:
        x0 = get_initial_guess(attempt)
        
        # Run SLSQP optimization
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_jac,
                constraints=cons,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < best_val: # check if valid/better
                # Verify and extract
                x_opt = res.x
                centers_opt = np.column_stack([x_opt[0::3], x_opt[1::3]])
                radii_opt = x_opt[2::3]
                
                # Check strict validity and calculate score
                val = np.sum(radii_opt)
                if val > best_val:
                    # Double check constraints strictly
                    valid = True
                    for i in range(n):
                        xi, yi, ri = centers_opt[i, 0], centers_opt[i, 1], radii_opt[i]
                        if ri <= 0 or xi < ri - 1e-9 or xi > 1 - ri + 1e-9 or yi < ri - 1e-9 or yi > 1 - yi - ri + 1e-9:
                            if yi < ri - 1e-9 or yi > 1 - ri + 1e-9:
                                valid = False
                                break
                    if valid:
                        # Check overlaps
                        for i in range(n):
                            for j in range(i+1, n):
                                d = np.linalg.norm(centers_opt[i] - centers_opt[j])
                                if d < radii_opt[i] + radii_opt[j] - 1e-9:
                                    valid = False
                                    break
                            if not valid:
                                break
                    if valid and val > best_val:
                        best_val = val
                        best_centers = centers_opt.copy()
                        best_radii = radii_opt.copy()
        except Exception:
            pass
            
        attempt += 1
        if attempt > 10:
            break

    if best_centers is not None:
        # Final safety shrink to guarantee strict validity
        for i in range(n):
            best_radii[i] = min(
                best_radii[i],
                best_centers[i, 0],
                1.0 - best_centers[i, 0],
                best_centers[i, 1],
                1.0 - best_centers[i, 1]
            )
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(best_centers[i] - best_centers[j])
                r_sum = best_radii[i] + best_radii[j]
                if d < r_sum:
                    factor = d / r_sum
                    best_radii[i] *= factor * 0.999999
                    best_radii[j] *= factor * 0.999999
        return best_centers, best_radii

    # Fallback to simple valid grid if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.99)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
