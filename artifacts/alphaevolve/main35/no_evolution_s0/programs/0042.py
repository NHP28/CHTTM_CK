"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_valid_packing(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        
        # SLSQP optimization
        x0 = np.concatenate([centers.flatten(), radii])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def grad_objective(x):
            g = np.zeros_like(x)
            g[2*n:] = -1.0
            return g
            
        cons = []
        # Containment constraints
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n+i]}) # x >= r
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n+i]}) # x <= 1 - r
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n+i] - x[2*n+i]}) # y >= r
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n+i] - x[2*n+i]}) # y <= 1 - r
            
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_con(i, j):
                    return {'type': 'ineq', 'fun': lambda x: np.sqrt((x[i] - x[j])**2 + (x[n+i] - x[n+j])**2) - (x[2*n+i] + x[2*n+j])}
                cons.append(make_dist_con(i, j))
                
        bounds = [(0, 1)] * (2 * n) + [(1e-5, 0.5)] * n
        
        try:
            res = minimize(objective, x0, method='SLSQP', jac=grad_objective, constraints=cons, bounds=bounds, options={'maxiter': 200, 'ftol': 1e-7})
            if res.success or res.fun < -0.1:
                opt_centers = np.column_stack((res.x[:n], res.x[n:2*n]))
                opt_radii = res.x[2*n:]
            else:
                opt_centers = centers
                opt_radii = radii
        except Exception:
            opt_centers = centers
            opt_radii = radii
            
        # Final safety shrink
        for i in range(n):
            opt_radii[i] = min(opt_radii[i], opt_centers[i, 0], 1 - opt_centers[i, 0], opt_centers[i, 1], 1 - opt_centers[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(opt_centers[i] - opt_centers[j])
                r_sum = opt_radii[i] + opt_radii[j]
                if d < r_sum:
                    factor = d / r_sum * 0.999999
                    opt_radii[i] *= factor
                    opt_radii[j] *= factor
        return opt_centers, opt_radii

    best_centers, best_radii = None, None
    best_score = -1

    def evaluate(c, r):
        nonlocal best_centers, best_radii, best_score
        # Check validity strictly
        r = np.maximum(r, 1e-6)
        c = np.clip(c, r[:, None], 1.0 - r[:, None])
        score = np.sum(r)
        if score > best_score:
            best_score = score
            best_centers = c.copy()
            best_radii = r.copy()

    # Strategy 1: Hexagonal / varied grid with gradient descent optimization
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.4 / k
    centers_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_init)
    
    # Try multiple initial distributions
    candidates = []
    candidates.append((centers_grid, radii_grid))
    
    # Random perturbations
    rng = np.random.default_rng(42)
    for _ in range(3):
        c_pert = centers_grid + rng.uniform(-0.03, 0.03, centers_grid.shape)
        r_pert = radii_grid * rng.uniform(0.7, 1.3, n)
        candidates.append((c_pert, r_pert))

    # Corner/Edge heavy distribution
    c_ce = rng.uniform(0.1, 0.9, (n, 2))
    r_ce = rng.uniform(0.02, 0.1, n)
    candidates.append((c_ce, r_ce))

    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        opt_c, opt_r = get_valid_packing(c_init, r_init)
        evaluate(opt_c, opt_r)

    if best_centers is None:
        return centers_grid, radii_grid

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
