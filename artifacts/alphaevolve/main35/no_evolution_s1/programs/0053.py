"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_centers = None
    best_radii = None
    best_score = -1.0

    def get_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal-ish grid
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        xs = np.linspace(0.1, 0.9, cols)
        ys = np.linspace(0.1, 0.9, rows)
        grid_pts = np.array([[x, y] for y in ys for x in xs][:n])
        r_init = np.full(n, 0.05)
        layouts.append((grid_pts, r_init))
        
        # 2. Corner and edge biased layout
        np.random.seed(42)
        pts = np.random.uniform(0.15, 0.85, size=(n, 2))
        # Push some towards corners
        if n >= 4:
            pts[0] = [0.1, 0.1]
            pts[1] = [0.9, 0.1]
            pts[2] = [0.1, 0.9]
            pts[3] = [0.9, 0.9]
        radii = np.random.uniform(0.03, 0.08, size=n)
        layouts.append((pts, radii))

        # 3. Random perturbations
        for _ in range(5):
            pts = np.random.uniform(0.1, 0.9, size=(n, 2))
            radii = np.random.uniform(0.04, 0.08, size=n)
            layouts.append((pts, radii))

        return layouts

    def objective(x):
        # We want to maximize sum of radii, so minimize negative sum
        return -np.sum(x[2*n:])

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # Box constraints: r_i <= c_x <= 1 - r_i, r_i <= c_y <= 1 - r_i
        # Implemented as inequalities >= 0
        box_lower_x = centers[:, 0] - radii
        box_upper_x = 1.0 - radii - centers[:, 0]
        box_lower_y = centers[:, 1] - radii
        box_upper_y = 1.0 - radii - centers[:, 1]
        
        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        dist_constraints = []
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                dist_constraints.append(d - (radii[i] + radii[j]))
                
        all_cons = np.concatenate([
            box_lower_x, box_upper_x, box_lower_y, box_upper_y,
            np.array(dist_constraints),
            radii - 1e-4  # radii must be positive
        ])
        return all_cons

    layouts = get_initial_layouts(n)
    
    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        cons = {'type': 'ineq', 'fun': constraints_func}
        
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                centers = res.x[:2*n].reshape((n, 2))
                radii = res.x[2*n:]
                
                # Verify validity and strictly enforce constraints by shrinking slightly if needed
                valid = True
                # Ensure box
                for i in range(n):
                    r = radii[i]
                    x, y = centers[i]
                    if x - r < 0 or x + r > 1 or y - r < 0 or y + r > 1 or r <= 0:
                        valid = False
                # Ensure disjoint
                for i in range(n):
                    for j in range(i + 1, n):
                        if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-8:
                            valid = False
                            
                if valid:
                    score = np.sum(radii)
                    if score > best_score:
                        best_score = score
                        best_centers = centers.copy()
                        best_radii = radii.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple valid grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safe adjustment to guarantee 1e-9 tolerance validity
    for _ in range(3):
        changed = False
        for i in range(n):
            r = best_radii[i]
            x, y = best_centers[i]
            slack = min(x - r, 1.0 - x - r, y - r, 1.0 - y - r)
            if slack < 1e-8:
                best_radii[i] -= 1e-8
                changed = True
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(best_centers[i] - best_centers[j])
                min_dist = best_radii[i] + best_radii[j]
                if dist < min_dist + 1e-8:
                    excess = (min_dist - dist + 1e-8) / 2.0
                    best_radii[i] = max(1e-5, best_radii[i] - excess)
                    best_radii[j] = max(1e-5, best_radii[j] - excess)
                    changed = True
        if not changed:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
