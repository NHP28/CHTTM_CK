"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal/Triangular layout with varying radii
        centers = []
        radii = []
        rows = 5
        cols = 6
        for r_idx in range(rows):
            y = 0.1 + r_idx * 0.2
            num_in_row = cols if r_idx % 2 == 0 else cols - 1
            for c_idx in range(num_in_row):
                x = (c_idx + (0.5 if r_idx % 2 != 0 else 0) + 0.5) / cols * 0.84 + 0.08
                if 0.05 <= x <= 0.95 and 0.05 <= y <= 0.95:
                    centers.append([x, y])
                    # Corners/edges can have larger radii, center smaller or vice versa
                    dist_center = np.hypot(x - 0.5, y - 0.5)
                    r = 0.06 + 0.03 * (1.0 - dist_center * 1.5)
                    radii.append(max(0.03, r))
        
        while len(centers) < n:
            centers.append([np.random.uniform(0.15, 0.85), np.random.uniform(0.15, 0.85)])
            radii.append(0.05)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))
        
        # 2. Corner-focused layout with large corner circles
        centers = []
        radii = []
        corners = [[0.18, 0.18], [0.82, 0.18], [0.18, 0.82], [0.82, 0.82]]
        for c in corners:
            centers.append(c)
            radii.append(0.15)
        
        # Add rings around center and edges
        ring1 = [[0.5, 0.15], [0.15, 0.5], [0.85, 0.5], [0.5, 0.85]]
        for c in ring1:
            centers.append(c)
            radii.append(0.09)
            
        ring2 = [[0.5, 0.5], [0.33, 0.33], [0.67, 0.33], [0.33, 0.67], [0.67, 0.67],
                 [0.33, 0.5], [0.67, 0.5], [0.5, 0.33], [0.5, 0.67]]
        for c in ring2:
            centers.append(c)
            radii.append(0.07)
            
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.04)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))
        
        # 3. Concentric ring + perturbation layout
        centers = []
        radii = []
        # Outer ring (10 circles)
        for i in range(10):
            angle = 2 * np.pi * i / 10
            r_dist = 0.38
            centers.append([0.5 + r_dist * np.cos(angle), 0.5 + r_dist * np.sin(angle)])
            radii.append(0.09)
        # Inner ring (10 circles)
        for i in range(10):
            angle = 2 * np.pi * i / 10 + 0.1
            r_dist = 0.20
            centers.append([0.5 + r_dist * np.cos(angle), 0.5 + r_dist * np.sin(angle)])
            radii.append(0.07)
        # Center and remaining
        while len(centers) < n:
            centers.append([0.5 + np.random.uniform(-0.05, 0.05), 0.5 + np.random.uniform(-0.05, 0.05)])
            radii.append(0.06)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))
        
        return layouts

    def make_valid(centers, radii):
        n_c = len(centers)
        for i in range(n_c):
            radii[i] = max(0.005, radii[i])
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            
        for _ in range(80):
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
    
    # Add perturbed versions of layouts to explore neighborhood
    base_layouts = list(layouts)
    for c_init, r_init in base_layouts:
        for _ in range(2):
            c_p = c_init + np.random.normal(0, 0.015, size=c_init.shape)
            r_p = r_init * np.random.uniform(0.95, 1.05, size=r_init.shape)
            layouts.append((c_p, r_p))

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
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
    else:
        # Final fine-tuning / inflation check
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
