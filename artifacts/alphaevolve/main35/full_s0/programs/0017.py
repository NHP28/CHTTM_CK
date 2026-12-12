"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Concentric / Ring layout with central circles and larger peripheral circles
        centers = []
        radii = []
        # Center circle
        centers.append([0.5, 0.5])
        radii.append(0.12)
        
        # Inner ring
        inner_count = 6
        for i in range(inner_count):
            angle = 2 * np.pi * i / inner_count
            r_dist = 0.25
            centers.append([0.5 + r_dist * np.cos(angle), 0.5 + r_dist * np.sin(angle)])
            radii.append(0.10)
            
        # Outer ring/boundary
        outer_count = n - len(centers)
        for i in range(outer_count):
            angle = 2 * np.pi * i / outer_count + 0.1
            r_dist = 0.38
            centers.append([0.5 + r_dist * np.cos(angle), 0.5 + r_dist * np.sin(angle)])
            radii.append(0.08)
            
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii.append(0.05)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))
        
        # 2. Hexagonal grid with size variation
        hex_centers = []
        hex_radii = []
        rows = 5
        for r_idx in range(rows):
            y = (r_idx + 0.5) / rows
            num_in_row = 6 if r_idx % 2 == 0 else 5
            for c_idx in range(num_in_row):
                x = (c_idx + (0.5 if r_idx % 2 != 0 else 0) + 0.5) / (6 if r_idx % 2 == 0 else 5.5)
                x = np.clip(x, 0.08, 0.92)
                y_c = np.clip(y, 0.08, 0.92)
                hex_centers.append([x, y_c])
                # Larger near corners/edges, smaller in middle
                dist_center = np.hypot(x - 0.5, y_c - 0.5)
                r = 0.06 + 0.06 * (dist_center / 0.5)
                hex_radii.append(r)
        
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            hex_radii.append(0.05)
        layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))

        # 3. Corner & Edge heavy layout
        ce_centers = [
            [0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85],
            [0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88],
            [0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7],
            [0.5, 0.35], [0.35, 0.5], [0.65, 0.5], [0.5, 0.65],
            [0.18, 0.35], [0.82, 0.35], [0.35, 0.18], [0.65, 0.18],
            [0.18, 0.65], [0.82, 0.65], [0.35, 0.82], [0.65, 0.82],
            [0.5, 0.5], [0.5, 0.95]
        ]
        ce_radii = [0.13, 0.13, 0.13, 0.13, 0.10, 0.10, 0.10, 0.10, 
                    0.09, 0.09, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08,
                    0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07,
                    0.07, 0.06]
        while len(ce_centers) < n:
            ce_centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            ce_radii.append(0.05)
        layouts.append((np.array(ce_centers[:n]), np.array(ce_radii[:n])))
        
        return layouts

    def make_valid(centers, radii):
        n_c = len(centers)
        for i in range(n_c):
            radii[i] = max(0.001, radii[i])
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
                            radii[i] *= 0.9
                            changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Add perturbed versions of layouts to explore more space within time budget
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
                res.append(radii_val[i] - 0.001)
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

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
