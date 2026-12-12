"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(centers, radii):
        # Enforce bounds
        centers[:, 0] = np.clip(centers[:, 0], radii, 1 - radii)
        centers[:, 1] = np.clip(centers[:, 1], radii, 1 - radii)
        
        # Shrink radii to ensure no overlaps and valid box boundaries
        for _ in range(50):
            changed = False
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                if radii[i] < 1e-12:
                    radii[i] = 1e-12
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        if sum_r > 0:
                            factor = d / sum_r * 0.999999
                            radii[i] *= factor
                            radii[j] *= factor
                            changed = True
            if not changed:
                break
        return centers, radii

    def generate_initial_layout(seed):
        rng = np.random.default_rng(seed)
        # Try a few strategies
        strat = seed % 3
        if strat == 0:
            # Grid with varied radii
            k = int(np.ceil(np.sqrt(n)))
            r = 0.5 / (k + 0.5)
            pts = []
            rads = []
            for i in range(k):
                for j in range(k):
                    if len(pts) < n:
                        pts.append([(i + 0.5) / k, (j + 0.5) / k])
                        rads.append(r * rng.uniform(0.7, 1.3))
            centers = np.array(pts[:n])
            radii = np.array(rads[:n])
        elif strat == 1:
            # Random uniform with larger bounds
            centers = rng.uniform(0.15, 0.85, size=(n, 2))
            radii = rng.uniform(0.03, 0.12, size=(n,))
        else:
            # Hexagonal-ish layout
            pts = []
            rads = []
            y = 0.1
            row = 0
            while len(pts) < n:
                x_offset = 0.05 if row % 2 == 0 else 0.15
                x = x_offset
                while x < 0.9 and len(pts) < n:
                    pts.append([x, y])
                    rads.append(0.06)
                    x += 0.12
                y += 0.1
                row += 1
            centers = np.array(pts[:n])
            radii = np.array(rads[:n])
            
        return make_valid(centers, radii)

    best_centers = None
    best_radii = None
    best_score = -1.0

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        c_init, r_init = generate_initial_layout(seed)
        seed += 1
        
        x0 = np.concatenate([c_init.flatten(), r_init])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        constraints = []
        
        # 1. Box constraints: r <= x <= 1-r, r <= y <= 1-r
        # x_i - r_i >= 0, 1 - r_i - x_i >= 0, etc.
        def box_constr(x):
            res = []
            for i in range(n):
                xi, yi, ri = x[2*i], x[2*i+1], x[2*n+i]
                res.append(xi - ri)
                res.append(1.0 - ri - xi)
                res.append(yi - ri)
                res.append(1.0 - ri - yi)
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': box_constr})

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j -> dist^2 - (r_i + r_j)^2 >= 0
        def overlap_constr(x):
            res = []
            for i in range(n):
                xi, yi, ri = x[2*i], x[2*i+1], x[2*n+i]
                for j in range(i + 1, n):
                    xj, yj, rj = x[2*j], x[2*j+1], x[2*n+j]
                    dx = xi - xj
                    dy = yi - yj
                    res.append(dx*dx + dy*dy - (ri + rj)**2)
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': overlap_constr})
        
        # Radius positive constraint
        def rad_constr(x):
            return x[2*n:] - 1e-5
        constraints.append({'type': 'ineq', 'fun': rad_constr})

        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                cur_centers = res.x[:2*n].reshape((n, 2))
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = make_valid(cur_centers, cur_radii)
                score = np.sum(cur_radii)
                if score > best_score:
                    best_score = score
                    best_centers = cur_centers.copy()
                    best_radii = cur_radii.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.99)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
