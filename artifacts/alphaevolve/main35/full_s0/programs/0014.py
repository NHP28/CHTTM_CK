"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Concentric / ring + corners layout
        centers = []
        radii = []
        # 4 corners
        corners = [[0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88]]
        for c in corners:
            centers.append(c)
            radii.append(0.12)
        # Inner rings and centers
        angles = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        for a in angles[:8]:
            r_dist = 0.3
            centers.append([0.5 + r_dist * np.cos(a), 0.5 + r_dist * np.sin(a)])
            radii.append(0.08)
        for a in angles[:12]:
            r_dist = 0.42
            centers.append([0.5 + r_dist * np.cos(a), 0.5 + r_dist * np.sin(a)])
            radii.append(0.07)
        while len(centers) < n:
            centers.append([0.5, 0.5])
            radii.append(0.06)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # 2. Dense Hexagonal / Triangular packed layers
        hex_centers = []
        hex_radii = []
        y = 0.1
        row = 0
        while y <= 0.9 and len(hex_centers) < n:
            x_offset = 0.1 if row % 2 == 0 else 0.2
            x = x_offset
            while x <= 0.9 and len(hex_centers) < n:
                # Larger radius near edges, smaller in middle or vice-versa
                r = 0.08 if (x < 0.2 or x > 0.8 or y < 0.2 or y > 0.8) else 0.065
                hex_centers.append([x, y])
                hex_radii.append(r)
                x += 0.18
            y += 0.16
            row += 1
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.15, 0.85), np.random.uniform(0.15, 0.85)])
            hex_radii.append(0.05)
        layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))

        # 3. Regular grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        grid_c, grid_r = [], []
        for i in range(k):
            for j in range(k):
                if len(grid_c) < n:
                    x = (i + 0.5) / k
                    y = (j + 0.5) / k
                    # Larger near corners
                    dist_corner = min(x, 1-x) + min(y, 1-y)
                    r = 0.05 + 0.05 * max(0, 0.5 - dist_corner)
                    grid_c.append([x, y])
                    grid_r.append(r)
        layouts.append((np.array(grid_c), np.array(grid_r)))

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
    
    # Add random perturbations of layouts to explore more space
    base_layouts = list(layouts)
    for c, r in base_layouts:
        for _ in range(2):
            c_p = c + np.random.normal(0, 0.015, size=c.shape)
            r_p = r * np.random.uniform(0.95, 1.05, size=r.shape)
            layouts.append((c_p, r_p))

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.82:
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
