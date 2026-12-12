"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()
    
    # Helper to check validity and make strictly valid
    def make_valid(c, r):
        c = np.clip(c, r[:, None], 1.0 - r[:, None])
        # Iterative relaxation to fix overlaps and boundary violations
        for _ in range(30):
            c = np.clip(c, r[:, None], 1.0 - r[:, None])
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    diff = c[i] - c[j]
                    dist = np.linalg.norm(diff)
                    min_dist = r[i] + r[j]
                    if dist < min_dist:
                        changed = True
                        if dist < 1e-9:
                            direction = np.array([1.0, 0.0])
                        else:
                            direction = diff / dist
                        overlap = min_dist - dist
                        c[i] += direction * (overlap * 0.5)
                        c[j] -= direction * (overlap * 0.5)
            c = np.clip(c, r[:, None], 1.0 - r[:, None])
            if not changed:
                break
        return c, r

    def get_initial_layouts():
        layouts = []
        
        # 1. Grid layout with jitter
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / (k + 0.5)
        centers_grid = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
        radii_grid = np.full(n, r_base * 0.9)
        layouts.append((centers_grid, radii_grid))
        
        # 2. Variable radii layout (larger in corners/edges)
        centers_var = centers_grid.copy()
        radii_var = np.zeros(n)
        for i in range(n):
            x, y = centers_var[i]
            edge_dist = min(x, y, 1-x, 1-y)
            radii_var[i] = max(0.03, 0.12 - edge_dist * 0.1)
        layouts.append((centers_var, radii_var))
        
        # 3. Hexagonal / staggered rows
        c_list = []
        r_list = []
        rows = 5
        cols = 6
        idx = 0
        for r_idx in range(rows):
            for c_idx in range(cols):
                if idx >= n:
                    break
                x = (c_idx + 0.5 + (r_idx % 2) * 0.5) / cols * 0.9 + 0.05
                y = (r_idx + 0.5) / rows * 0.9 + 0.05
                c_list.append([x, y])
                r_list.append(0.045)
                idx += 1
        if len(c_list) == n:
            layouts.append((np.array(c_list), np.array(r_list)))
            
        # 4. Random layout with diverse sizes
        rng = np.random.default_rng(42)
        c_rand = rng.uniform(0.1, 0.9, size=(n, 2))
        r_rand = rng.uniform(0.03, 0.09, size=n)
        layouts.append((c_rand, r_rand))
        
        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts()
    
    # Also add some randomized restarts of best layouts
    extra_layouts = []
    for c, r in layouts:
        rng = np.random.default_rng(1337)
        for _ in range(3):
            c_pert = np.clip(c + rng.normal(0, 0.02, size=c.shape), r[:, None], 1.0 - r[:, None])
            r_pert = np.clip(r * rng.uniform(0.8, 1.1, size=r.shape), 0.01, 0.3)
            extra_layouts.append((c_pert, r_pert))
    layouts.extend(extra_layouts)

    # Optimization objective: maximize sum of radii -> minimize negative sum
    def objective(x):
        radii = x[2*n:]
        return -np.sum(radii)

    # Constraints
    def constraint_bounds(x):
        # x_i - r_i >= 0, 1 - x_i - r_i >= 0
        c = x[:2*n].reshape(n, 2)
        r = x[2*n:]
        res = []
        for i in range(n):
            res.append(c[i, 0] - r[i])
            res.append(1.0 - c[i, 0] - r[i])
            res.append(c[i, 1] - r[i])
            res.append(1.0 - c[i, 1] - r[i])
            res.append(r[i] - 0.005) # min radius
        return np.array(res)

    def constraint_overlap(x):
        c = x[:2*n].reshape(n, 2)
        r = x[2*n:]
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                res.append(dist - (r[i] + r[j]))
        return np.array(res)

    constraints = [
        {'type': 'ineq', 'fun': constraint_bounds},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]

    for idx, (c_init, r_init) in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.75:
            break
            
        c_init, r_init = make_valid(c_init, r_init)
        x0 = np.concatenate([c_init.flatten(), r_init])
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-5}
            )
            
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape(n, 2)
                r_opt = res.x[2*n:]
                # Strict validation & shrinking to guarantee feasibility
                c_opt, r_opt = make_valid(c_opt, r_opt)
                
                # Check actual validity
                valid = True
                score = np.sum(r_opt)
                
                # Check bounds
                for i in range(n):
                    if c_opt[i, 0] < r_opt[i] - 1e-9 or c_opt[i, 0] > 1.0 - r_opt[i] + 1e-9:
                        valid = False
                    if c_opt[i, 1] < r_opt[i] - 1e-9 or c_opt[i, 1] > 1.0 - r_opt[i] + 1e-9:
                        valid = False
                    if r_opt[i] <= 0:
                        valid = False
                
                # Check overlaps
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.linalg.norm(c_opt[i] - c_opt[j])
                        if dist < (r_opt[i] + r_opt[j]) - 1e-9:
                            valid = False
                            
                if valid and score > best_score:
                    best_score = score
                    best_centers = c_opt.copy()
                    best_radii = r_opt.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
