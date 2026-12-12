"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Optimized 26-circle layout (large in corners, medium along sides, small filling center)
        # We can construct specific known good patterns or parametric families.
        centers = []
        radii = []
        
        # Let's create a hierarchical packing structure
        # Corners (large)
        c_r = 0.22
        corners = [
            [c_r, c_r], [1 - c_r, c_r], [c_r, 1 - c_r], [1 - c_r, 1 - c_r]
        ]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(c_r)
            
        # Edges (medium)
        edge_r = 0.12
        edges = [
            [0.5, edge_r], [edge_r, 0.5], [1 - edge_r, 0.5], [0.5, 1 - edge_r],
            [0.25, edge_r], [0.75, edge_r], [edge_r, 0.25], [edge_r, 0.75],
            [1 - edge_r, 0.25], [1 - edge_r, 0.75], [0.25, 1 - edge_r], [0.75, 1 - edge_r]
        ]
        for c in edges:
            if len(centers) < n:
                centers.append(c)
                radii.append(edge_r)
                
        # Inner / Center (smaller circles to fill remaining space)
        inner_r = 0.07
        inner_grid = [
            [0.5, 0.5],
            [0.35, 0.35], [0.65, 0.35], [0.35, 0.65], [0.65, 0.65],
            [0.5, 0.3], [0.5, 0.7], [0.3, 0.5], [0.7, 0.5],
            [0.2, 0.35], [0.8, 0.35], [0.35, 0.2], [0.35, 0.8]
        ]
        for c in inner_grid:
            if len(centers) < n:
                centers.append(c)
                radii.append(inner_r)
                
        # Fill any remaining with random valid-ish positions
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.05)
            
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))
        
        # Layout 2: Concentric ring / spiral / perturbed hexagonal lattice
        hex_centers = []
        hex_radii = []
        # Hexagonal-like rows with varying radii
        rows = 5
        y_coords = np.linspace(0.1, 0.9, rows)
        for i, y in enumerate(y_coords):
            x_offset = 0.1 if i % 2 == 0 else 0.2
            x_coords = np.linspace(x_offset, 1 - x_offset, 6)
            for x in x_coords:
                if len(hex_centers) < n:
                    r = 0.08 if (i == 0 or i == rows - 1) else 0.065
                    hex_centers.append([x, y])
                    hex_radii.append(r)
        
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.15, 0.85), np.random.uniform(0.15, 0.85)])
            hex_radii.append(0.05)
            
        layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))
        
        # Layout 3: Random diverse configuration
        np.random.seed(42)
        rand_c = np.random.uniform(0.15, 0.85, size=(n, 2))
        rand_r = np.random.uniform(0.05, 0.15, size=(n,))
        layouts.append((rand_c, rand_r))
        
        return layouts

    def make_valid(centers, radii):
        n_c = len(centers)
        for i in range(n_c):
            radii[i] = max(0.005, radii[i])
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
                            radii[i] *= 0.9
                            changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Add random restarts if time permits
    restart_count = 0
    while time.perf_counter() - start_time < time_budget * 0.4 and restart_count < 5:
        np.random.seed(int(time.perf_counter() * 1000) % 10000)
        rand_c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rand_r = np.random.uniform(0.04, 0.14, size=(n,))
        layouts.append((rand_c, rand_r))
        restart_count += 1

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.9:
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
                res.append(radii_val[i] - 0.002)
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
                options={'maxiter': 300, 'ftol': 1e-6}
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
