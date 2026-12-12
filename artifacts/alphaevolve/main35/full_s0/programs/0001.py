"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Corner-edge-center hierarchy
        # Large circles in corners, medium on edges/corners, small filling
        centers = []
        radii = []
        
        # 4 corners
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
            
        # Add more structured points if n=26
        # Let's generate a diverse set of candidate layouts
        
        # Grid layout with staggered sizes
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        grid_centers = []
        grid_radii = []
        for i in range(k):
            for j in range(k):
                if len(grid_centers) < n:
                    x = (i + 0.5) / k
                    y = (j + 0.5) / k
                    # Vary radii based on position
                    r = r_base * (0.8 + 0.4 * np.sin(i * np.pi / k) * np.sin(j * np.pi / k))
                    r = max(0.03, min(r, 0.25))
                    grid_centers.append([x, y])
                    grid_radii.append(r)
        layouts.append((np.array(grid_centers), np.array(grid_radii)))
        
        # Hexagonal / triangular lattice layout
        hex_centers = []
        hex_radii = []
        row = 0
        y = 0.08
        while y <= 0.92 and len(hex_centers) < n:
            col = 0
            x_offset = 0.08 if (row % 2 == 0) else 0.16
            x = x_offset
            while x <= 0.92 and len(hex_centers) < n:
                r = 0.07 + 0.02 * (row % 3)
                hex_centers.append([x, y])
                hex_radii.append(r)
                x += 0.2
                col += 1
            y += 0.17
            row += 1
        # Pad or truncate to n
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            hex_radii.append(0.05)
        layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))
        
        return layouts

    def make_valid(centers, radii):
        # Clip centers and radii to ensure validity, then iteratively shrink if overlapping
        n_c = len(centers)
        for i in range(n_c):
            radii[i] = max(0.01, radii[i])
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            
        for _ in range(50):
            changed = False
            for i in range(n_c):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                for j in range(i + 1, n_c):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        if d > 1e-12:
                            factor = d / sum_r
                            radii[i] *= factor * 0.999
                            radii[j] *= factor * 0.999
                            changed = True
                        else:
                            radii[i] *= 0.9
                            changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Also add some random restarts if time permits
    while time.perf_counter() - start_time < time_budget * 0.3 and len(layouts) < 6:
        rand_c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rand_r = np.random.uniform(0.04, 0.12, size=(n,))
        layouts.append((rand_c, rand_r))

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        # Optimize using SLSQP
        x0 = np.hstack([init_centers.flatten(), init_radii])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def constraint_bounds(x):
            centers_val = x[:2*n].reshape((n, 2))
            radii_val = x[2*n:]
            # Box constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
            res = []
            for i in range(n):
                res.append(centers_val[i, 0] - radii_val[i])
                res.append(1 - radii_val[i] - centers_val[i, 0])
                res.append(centers_val[i, 1] - radii_val[i])
                res.append(1 - radii_val[i] - centers_val[i, 1])
                res.append(radii_val[i] - 0.005) # min radius
            # Distance constraints: dist >= r_i + r_j
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers_val[i] - centers_val[j])
                    res.append(d - (radii_val[i] + radii_val[j]))
            return np.array(res)

        try:
            # Quick optimization with SLSQP
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraint_bounds},
                options={'maxiter': 150, 'ftol': 1e-4}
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
