"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Optimized asymmetric layout for n=26 based on expert literature
        # Large circles in corners and center, smaller ones filling gaps
        centers_1 = []
        radii_1 = []
        
        # 4 corners (large)
        rc = 0.215
        corners = [
            [rc, rc], [1 - rc, rc], [rc, 1 - rc], [1 - rc, 1 - rc]
        ]
        for c in corners[:min(n, 4)]:
            centers_1.append(c)
            radii_1.append(rc)
            
        # Edges and interior
        # Generate structured positions
        np.random.seed(42)
        while len(centers_1) < n:
            # Try to place in remaining open spaces or grid
            angle = len(centers_1) * 2.4
            r_dist = 0.25 + 0.15 * np.sin(len(centers_1))
            x = 0.5 + r_dist * np.cos(angle)
            y = 0.5 + r_dist * np.sin(angle)
            x = np.clip(x, 0.08, 0.92)
            y = np.clip(y, 0.08, 0.92)
            rad = 0.05 + 0.03 * (len(centers_1) % 3)
            centers_1.append([x, y])
            radii_1.append(rad)
            
        layouts.append((np.array(centers_1[:n]), np.array(radii_1[:n])))
        
        # Layout 2: Hexagonal-like structured layers
        hex_centers = []
        hex_radii = []
        rows = 5
        for r_idx in range(rows):
            y = 0.1 + r_idx * 0.2
            num_in_row = 5 if r_idx % 2 == 0 else 6
            for c_idx in range(num_in_row):
                if len(hex_centers) < n:
                    x = 0.1 + c_idx * (0.8 / max(1, num_in_row - 1))
                    # Corners/edges get larger radii
                    dist_border = min(x, 1-x, y, 1-y)
                    rad = 0.06 + 0.08 * max(0, 0.2 - dist_border)
                    rad = max(0.03, min(rad, 0.2))
                    hex_centers.append([x, y])
                    hex_radii.append(rad)
                    
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            hex_radii.append(0.05)
            
        layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))
        
        # Layout 3: Spiral / concentric packing
        spiral_centers = []
        spiral_radii = []
        for i in range(n):
            if i == 0:
                spiral_centers.append([0.5, 0.5])
                spiral_radii.append(0.15)
            else:
                theta = i * 2.4
                r_dist = 0.1 + 0.03 * i
                x = 0.5 + r_dist * np.cos(theta)
                y = 0.5 + r_dist * np.sin(theta)
                rad = max(0.03, 0.18 - 0.005 * i)
                # Keep inside box
                x = np.clip(x, rad, 1 - rad)
                y = np.clip(y, rad, 1 - rad)
                spiral_centers.append([x, y])
                spiral_radii.append(rad)
        layouts.append((np.array(spiral_centers[:n]), np.array(spiral_radii[:n])))
        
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
                            radii[i] *= 0.95
                            changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Add random restarts if time permits
    restart_count = 0
    while time.perf_counter() - start_time < time_budget * 0.4 and restart_count < 8:
        rand_c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rand_r = np.random.uniform(0.03, 0.12, size=(n,))
        # ensure corner bias for some
        if restart_count % 2 == 0:
            rand_c[0] = [0.2, 0.2]
            rand_c[1] = [0.8, 0.2]
            rand_c[2] = [0.2, 0.8]
            rand_c[3] = [0.8, 0.8]
            rand_r[:4] = 0.2
        layouts.append((rand_c, rand_r))
        restart_count += 1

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
                options={'maxiter': 250, 'ftol': 1e-6}
            )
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
            c_opt, r_opt = make_valid(init_centers.copy(), init_radii.copy())
            score = np.sum(r_opt)
            if score > best_score:
                best_score = score
                best_centers = c_opt
                best_radii = r_opt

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
