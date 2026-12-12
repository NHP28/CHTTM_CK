"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Corner-edge-center structured layout (good for mixing sizes)
        centers = []
        radii = []
        
        # Large corner circles
        cr = 0.23
        corners = [[cr, cr], [1-cr, cr], [cr, 1-cr], [1-cr, 1-cr]]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(cr)
            
        # Edge/mid circles
        er = 0.15
        edges = [[0.5, er], [er, 0.5], [1-er, 0.5], [0.5, 1-er], 
                 [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]
        for c in edges:
            if len(centers) < n:
                centers.append(c)
                radii.append(er)
                
        # Fill remainder with smaller circles in interior grid/random
        while len(centers) < n:
            angle = len(centers) * 2.4
            rad_dist = 0.25 + 0.15 * (len(centers) % 3)
            cx = 0.5 + rad_dist * np.cos(angle)
            cy = 0.5 + rad_dist * np.sin(angle)
            r = 0.08
            cx = np.clip(cx, r, 1-r)
            cy = np.clip(cy, r, 1-r)
            centers.append([cx, cy])
            radii.append(r)
            
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))
        
        # 2. Hexagonal / triangular packed layout
        hex_centers = []
        hex_radii = []
        y = 0.1
        row = 0
        while y <= 0.9 and len(hex_centers) < n:
            x_offset = 0.1 if row % 2 == 0 else 0.2
            x = x_offset
            while x <= 0.9 and len(hex_centers) < n:
                r = 0.08 + 0.01 * (row % 3)
                hex_centers.append([x, y])
                hex_radii.append(r)
                x += 0.2
                row += 1
            y += 0.17
            row += 1
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            hex_radii.append(0.06)
        layouts.append((np.array(hex_centers[:n]), np.array(hex_radii[:n])))
        
        # 3. Concentric ring layout
        ring_centers = []
        ring_radii = []
        ring_centers.append([0.5, 0.5])
        ring_radii.append(0.18)
        for i in range(n - 1):
            angle = i * 2 * np.pi / (n - 1)
            dist = 0.36
            cx = 0.5 + dist * np.cos(angle)
            cy = 0.5 + dist * np.sin(angle)
            r = 0.09
            cx = np.clip(cx, r, 1-r)
            cy = np.clip(cy, r, 1-r)
            ring_centers.append([cx, cy])
            ring_radii.append(r)
        layouts.append((np.array(ring_centers[:n]), np.array(ring_radii[:n])))
        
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
    
    # Add randomized variations if time allows
    while time.perf_counter() - start_time < time_budget * 0.4 and len(layouts) < 8:
        base_c, base_r = layouts[np.random.randint(len(layouts))]
        rand_c = np.clip(base_c + np.random.normal(0, 0.03, size=(n, 2)), 0.05, 0.95)
        rand_r = np.clip(base_r * np.random.uniform(0.9, 1.1, size=(n,)), 0.02, 0.3)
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
                res.append(radii_val[i] - 0.01)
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
