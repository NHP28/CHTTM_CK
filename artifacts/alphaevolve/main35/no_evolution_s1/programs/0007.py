"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _generate_initial_layouts(n):
    layouts = []
    
    # Layout 1: Mixed sizes - large in corners/center, small filling gaps
    np.random.seed(42)
    centers = np.random.uniform(0.15, 0.85, (n, 2))
    # Place corners
    if n >= 4:
        centers[0] = [0.15, 0.15]
        centers[1] = [0.85, 0.15]
        centers[2] = [0.15, 0.85]
        centers[3] = [0.85, 0.85]
    radii = np.random.uniform(0.05, 0.15, n)
    if n >= 4:
        radii[0:4] = 0.14
    layouts.append((centers, radii))
    
    # Layout 2: Grid-based with varied radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    c_list = []
    r_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) < n:
                c_list.append([(2 * i + 1) * r_base, (2 * j + 1) * r_base])
                r_list.append(r_base * 0.95)
    centers = np.array(c_list)
    radii = np.array(r_list)
    layouts.append((centers, radii))
    
    # Layout 3: Perturbed hexagonal lattice
    c_list = []
    r_list = []
    row = 0
    y = 0.1
    while len(c_list) < n and y <= 0.9:
        x_offset = 0.1 if row % 2 == 0 else 0.2
        x = x_offset
        while len(c_list) < n and x <= 0.9:
            c_list.append([x, y])
            r_list.append(0.08)
            x += 0.18
        y += 0.16
        row += 1
    while len(c_list) < n:
        c_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        r_list.append(0.06)
    layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))
    
    return layouts

def _repair_and_evaluate(centers, radii, n):
    # Ensure bounds
    for i in range(n):
        radii[i] = max(1e-4, radii[i])
        radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
    
    # Resolve overlaps by shrinking
    for _ in range(5):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    factor = dist / min_dist if min_dist > 0 else 1.0
                    radii[i] *= factor * 0.99
                    radii[j] *= factor * 0.99
                    changed = True
        if not changed:
            break
            
    # Final boundary check
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
        radii[i] = max(radii[i], 1e-5)
        
    return centers, radii, np.sum(radii)

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    time_limit = time_budget * 0.85
    
    layouts = _generate_initial_layouts(n)
    
    best_centers = None
    best_radii = None
    best_score = -1.0
    
    # Try initial layouts first
    for centers, radii in layouts:
        centers, radii, score = _repair_and_evaluate(centers, radii, n)
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_radii = radii.copy()
            
    # SLSQP Optimization
    def objective(x):
        # maximize sum of radii -> minimize negative sum of radii
        return -np.sum(x[2*n:])

    def get_bounds(n):
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r
        return bounds

    def get_constraints(n):
        cons = []
        # Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        for i in range(n):
            # x - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx] - x[2*n+idx]})
            # 1 - x - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx] - x[2*n+idx]})
            # y - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx+1] - x[2*n+idx]})
            # 1 - y - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx+1] - x[2*n+idx]})
            
        # Non-overlap constraints: dist(i, j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.hypot(x[2*i]-x[2*j], x[2*i+1]-x[2*j+1]) - (x[2*n+i] + x[2*n+j])
                })
        return cons

    bounds = get_bounds(n)
    cons = get_constraints(n)
    
    # Run optimization on current best or randomized variants
    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_limit:
            break
            
        x0 = np.concatenate([centers.flatten(), radii.flatten()])
        
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, 
                           options={'maxiter': 200, 'ftol': 1e-5})
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape((n, 2))
                r_opt = opt_x[2*n:]
                c_opt, r_opt, score = _repair_and_evaluate(c_opt, r_opt, n)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass
            
    # If time permits, do random restart local search
    while time.perf_counter() - start_time < time_limit:
        centers = best_centers + np.random.normal(0, 0.02, best_centers.shape)
        radii = best_radii * np.random.uniform(0.95, 1.05, best_radii.shape)
        centers, radii, _ = _repair_and_evaluate(centers, radii, n)
        x0 = np.concatenate([centers.flatten(), radii.flatten()])
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, 
                           options={'maxiter': 100, 'ftol': 1e-4})
            if res.fun < 0:
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape((n, 2))
                r_opt = opt_x[2*n:]
                c_opt, r_opt, score = _repair_and_evaluate(c_opt, r_opt, n)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            break
            
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)
        
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
