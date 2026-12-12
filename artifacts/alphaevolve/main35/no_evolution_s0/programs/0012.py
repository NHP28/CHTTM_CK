"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def get_initial_layout(n):
    # Construct a diverse initial layout with varying sizes
    # E.g., larger circles near corners/edges and smaller inside, or quasi-hexagonal
    np.random.seed(42)
    # Start with some preset positions and radii
    centers = []
    radii = []
    
    # Place some corners and edge circles
    # 4 corners
    corner_r = 0.15
    centers.extend([[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]])
    radii.extend([corner_r]*4)
    
    # Fill remaining with grid/random jitter
    rem = n - len(centers)
    grid_k = int(np.ceil(np.sqrt(rem)))
    step = 1.0 / (grid_k + 1)
    for i in range(grid_k):
        for j in range(grid_k):
            if len(centers) < n:
                x = (i + 1) * step + np.random.uniform(-0.02, 0.02)
                y = (j + 1) * step + np.random.uniform(-0.02, 0.02)
                r = np.random.uniform(0.04, 0.08)
                # clip to valid box
                x = np.clip(x, r, 1 - r)
                y = np.clip(y, r, 1 - r)
                centers.append([x, y])
                radii.append(r)
                
    return np.array(centers), np.array(radii)

def make_valid(centers, radii):
    n = len(radii)
    # Ensure boundary constraints
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
    radii = np.maximum(radii, 1e-5)
    
    # Resolve overlaps iteratively
    for _ in range(50):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    if dist < 1e-8:
                        centers[j] += np.random.uniform(-1e-4, 1e-4, 2)
                        dist = np.linalg.norm(centers[i] - centers[j])
                    overlap = min_dist - dist
                    # scale down radii slightly
                    factor = (dist / min_dist) * 0.99
                    radii[i] *= factor
                    radii[j] *= factor
                    changed = True
        # Also enforce bounds
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
        if not changed:
            break
    return centers, radii

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers, best_radii = get_initial_layout(n)
    best_centers, best_radii = make_valid(best_centers, best_radii)
    best_score = np.sum(best_radii)
    
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        attempts += 1
        centers_init, radii_init = get_initial_layout(n)
        if attempts > 1:
            # Perturb
            centers_init += np.random.normal(0, 0.03, centers_init.shape)
            radii_init += np.random.normal(0, 0.01, radii_init.shape)
            
        centers_init, radii_init = make_valid(centers_init, radii_init)
        
        x0 = np.hstack([centers_init.flatten(), radii_init])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
            
        def jac_objective(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        # 1. Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # Equivalent to: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        # 2. Distance constraints: dist(c_i, c_j) >= r_i + r_j
        
        cons = []
        # Boundaries
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
            # r_i >= 1e-4
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-4})

        # Pairwise distances
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            def dist_ineq(x, i=i, j=j):
                dx = x[i] - x[j]
                dy = x[n + i] - x[n + j]
                return np.sqrt(dx*dx + dy*dy + 1e-12) - (x[2*n + i] + x[2*n + j])
            cons.append({'type': 'ineq', 'fun': dist_ineq})
            
        res = minimize(objective, x0, method='SLSQP', jac=jac_objective, constraints=cons, 
                       options={'maxiter': 100, 'ftol': 1e-6, 'disp': False})
                       
        if res.success or res.fun < -best_score:
            curr_centers = np.column_stack([res.x[:n], res.x[n:2*n]])
            curr_radii = res.x[2*n:]
            curr_centers, curr_radii = make_valid(curr_centers, curr_radii)
            curr_score = np.sum(curr_radii)
            if curr_score > best_score:
                best_score = curr_score
                best_centers = curr_centers
                best_radii = curr_radii
                
    # Final cleanup to guarantee strict validity
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
