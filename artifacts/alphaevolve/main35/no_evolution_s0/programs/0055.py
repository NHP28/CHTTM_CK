"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def generate_initial_layout(n):
    # Try different structured initial guesses for variety
    layouts = []
    
    # 1. Hexagonal-ish packing or randomized sizes
    np.random.seed(42)
    # Different radii sizes
    radii = np.random.uniform(0.04, 0.12, n)
    radii.sort()
    radii = radii[::-1] # largest first
    
    centers = np.random.uniform(0.15, 0.85, (n, 2))
    layouts.append((centers, radii))
    
    # 2. Corner/Edge biased large circles with small ones in between
    centers = []
    radii = []
    # Corners
    corner_r = 0.15
    corners = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
    for c in corners[:min(n, 4)]:
        centers.append(c)
        radii.append(corner_r)
    
    # Fill the rest with smaller circles
    while len(centers) < n:
        r = np.random.uniform(0.03, 0.09)
        c = [np.random.uniform(r, 1-r), np.random.uniform(r, 1-r)]
        centers.append(c)
        radii.append(r)
        
    layouts.append((np.array(centers), np.array(radii)))
    
    return layouts


def pack_objective(vars_flat, n):
    # Maximize sum of radii -> minimize negative sum of radii
    radii = vars_flat[2*n:]
    return -np.sum(radii)


def pack_constraints(vars_flat, n):
    centers = vars_flat[:2*n].reshape((n, 2))
    radii = vars_flat[2*n:]
    
    # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
    # Distance constraints: dist(c_i, c_j) - r_i - r_j >= 0 for all i < j
    
    constraints = []
    # Boundaries
    for i in range(n):
        x, y = centers[i]
        r = radii[i]
        constraints.append(x - r)
        constraints.append(1 - x - r)
        constraints.append(y - r)
        constraints.append(1 - y - r)
        constraints.append(r - 0.01) # minimum radius
        
    # Overlaps
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            constraints.append(dist - (radii[i] + radii[j]))
            
    return np.array(constraints)


def make_valid(centers, radii, n):
    # Shrink radii and push slightly to ensure strict validity
    centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
    for _ in range(20):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                min_d = radii[i] + radii[j]
                if d < min_d:
                    if d > 1e-12:
                        diff = (min_d - d) / d
                        shift = 0.5 * diff * (centers[j] - centers[i])
                        centers[i] -= shift
                        centers[j] += shift
                    else:
                        centers[i] += np.random.uniform(-1e-4, 1e-4, 2)
                    radii[i] *= 0.99
                    radii[j] *= 0.99
                    changed = True
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        if not changed:
            break
            
    # Final boundary clamp
    radii = np.maximum(radii, 0.005)
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
    return centers, radii


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_score = -1.0
    best_centers = None
    best_radii = None
    
    layouts = generate_initial_layout(n)
    
    # Add a fallback grid layout
    k = int(np.ceil(np.sqrt(n)))
    r_grid = 0.45 / k
    grid_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    grid_radii = np.full(n, r_grid * 0.9)
    layouts.append((grid_centers, grid_radii))
    
    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([centers.flatten(), radii])
        
        # Define bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.005, 0.5)) # r
            
        try:
            res = minimize(
                pack_objective,
                x0,
                args=(n,),
                method='SLSQP',
                bounds=bounds,
                constraints={'type': 'ineq', 'fun': pack_constraints, 'args': (n,)},
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                opt_centers = res.x[:2*n].reshape((n, 2))
                opt_radii = res.x[2*n:]
                opt_centers, opt_radii = make_valid(opt_centers, opt_radii, n)
                score = np.sum(opt_radii)
                if score > best_score:
                    best_score = score
                    best_centers = opt_centers
                    best_radii = opt_radii
        except Exception:
            pass
            
    # If optimization failed or wasn't run, use the best fallback
    if best_centers is None:
        best_centers, best_radii = make_valid(grid_centers, grid_radii, n)
        
    # Try random restarts with perturbation until time budget allows
    while time.perf_counter() - start_time < time_budget * 0.85:
        if best_centers is None:
            break
        pert_centers = best_centers + np.random.normal(0, 0.01, best_centers.shape)
        pert_radii = best_radii * np.random.uniform(0.98, 1.02, n)
        pert_centers, pert_radii = make_valid(pert_centers, pert_radii, n)
        score = np.sum(pert_radii)
        if score > best_score:
            best_score = score
            best_centers = pert_centers
            best_radii = pert_radii
            
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
