"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Structured hierarchical layout (corners, edges, center)
        centers = []
        radii = []
        
        # 4 larger circles in corners
        corner_r = 0.22
        corners = [
            [corner_r, corner_r],
            [1 - corner_r, corner_r],
            [corner_r, 1 - corner_r],
            [1 - corner_r, 1 - corner_r]
        ]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(corner_r)
            
        # Grid layout with variable sizes for remaining circles
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.38 / k
        grid_centers = []
        grid_radii = []
        for i in range(k):
            for j in range(k):
                if len(grid_centers) < n:
                    x = (i + 0.5) / k
                    y = (j + 0.5) / k
                    r = r_base * (0.75 + 0.5 * np.sin(i * np.pi / k) * np.sin(j * np.pi / k))
                    r = max(0.025, min(r, 0.25))
                    grid_centers.append([x, y])
                    grid_radii.append(r)
        layouts.append((np.array(grid_centers[:n]), np.array(grid_radii[:n])))
        
        # Layout 2: Hexagonal lattice with randomized perturbations
        for seed_val in [42, 123, 999]:
            np.random.seed(seed_val)
            hex_centers = []
            hex_radii = []
            row = 0
            y = 0.08
            while y <= 0.92 and len(hex_centers) < n:
                x_offset = 0.08 if (row % 2 == 0) else 0.16
                x = x_offset
                while x <= 0.92 and len(hex_centers) < n:
                    r = 0.06 + 0.03 * ((row + col := 1) % 3)
                    hex_centers.append([x + np.random.uniform(-0.02, 0.02), y + np.random.uniform(-0.02, 0.02)])
                    hex_radii.append(r)
                    x += 0.19
                y += 0.16
                row += 1
            while len(hex_centers) < n:
                hex_centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
                hex_radii.append(0.04)
            layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))
        
        # Layout 3: Concentric ring / spiral-like distribution
        np.random.seed(0)
        spiral_centers = []
        spiral_radii = []
        for i in range(n):
            angle = i * 2.4
            radius_dist = 0.1 + 0.38 * np.sqrt((i + 1) / n)
            x = 0.5 + radius_dist * np.cos(angle)
            y = 0.5 + radius_dist * np.sin(angle)
            r = max(0.02, 0.12 - 0.003 * i)
            spiral_centers.append([np.clip(x, 0.05, 0.95), np.clip(y, 0.05, 0.95)])
            spiral_radii.append(r)
        layouts.append((np.array(spiral_centers), np.array(spiral_radii)))
        
        return layouts

    def make_valid(centers, radii):
        n_c = len(centers)
        for i in range(n_c):
            radii[i] = max(0.001, radii[i])
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            
        for _ in range(100):
            changed = False
            for i in range(n_c):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                for j in range(i + 1, n_c):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        if d > 1e-12:
                            factor = d / sum_r
                            radii[i] *= factor * 0.9999
                            radii[j] *= factor * 0.9999
                            changed = True
                        else:
                            radii[i] *= 0.95
                            changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Add random restarts if time permits
    while time.perf_counter() - start_time < time_budget * 0.4 and len(layouts) < 8:
        rand_c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rand_r = np.random.uniform(0.03, 0.12, size=(n,))
        layouts.append((rand_c, rand_r))

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.88:
            break
            
        x0 = np.hstack([init_centers.flatten(), init_radii])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def constraint_bounds(x):
            centers_val = x[:2*n].reshape((n, 2))
            radii_val = x[2*n:]
            res = []
            for i in range(n):
                res.append(centers_val[i, 0] - radii_val[i])
                res.append(1 - radii_val[i] - centers_val[i, 0])
                res.append(centers_val[i, 1] - radii_val[i])
                res.append(1 - radii_val[i] - centers_val[i, 1])
                res.append(radii_val[i] - 0.005)
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers_val[i] - centers_val[j])
                    res.append(d - (radii_val[i] + radii_val[j]))
            return np.array(res)

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraint_bounds},
                options={'maxiter': 250, 'ftol': 1e-5}
            )
            if res.success or res.fun < -0.1:
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape((n, 2))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            continue

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
