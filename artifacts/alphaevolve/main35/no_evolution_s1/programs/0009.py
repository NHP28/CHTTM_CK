"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _validate(centers, radii, n):
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    # Check containment
    if np.any(centers[:, 0] - radii < 0) or np.any(centers[:, 0] + radii > 1):
        return False
    if np.any(centers[:, 1] - radii < 0) or np.any(centers[:, 1] + radii > 1):
        return False
    # Check overlap
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dist, np.inf)
    r_sum = radii[:, None] + radii[None, :]
    if np.any(dist < r_sum - 1e-9):
        return False
    return True

def _make_feasible(centers, radii, n):
    # Ensure exact feasibility
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    for _ in range(20):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                min_d = radii[i] + radii[j]
                if d < min_d:
                    if d > 1e-12:
                        dir_vec = (centers[j] - centers[i]) / d
                        excess = min_d - d
                        centers[i] -= dir_vec * (excess * 0.5)
                        centers[j] += dir_vec * (excess * 0.5)
                    else:
                        centers[j] += 1e-5 * (np.random.rand(2) - 0.5)
                    changed = not changed
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    # Shrink radii slightly if needed
    for i in range(n):
        r_max = min(centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
        radii[i] = min(radii[i], r_max)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            if radii[i] + radii[j] > d:
                factor = d / (radii[i] + radii[j])
                radii[i] *= factor * 0.999
                radii[j] *= factor * 0.999
    return centers, radii

def _generate_initial_layout(n):
    # Try to place larger circles in corners/edges, smaller in middle
    centers = []
    radii = []
    
    # Corners
    corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
    for c in corners:
        if len(centers) < n:
            centers.append(c)
            radii.append(0.12)
            
    # Edges
    edges = [[0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88]]
    for c in edges:
        if len(centers) < n:
            centers.append(c)
            radii.append(0.10)
            
    # Fill remaining with grid or random perturbation
    while len(centers) < n:
        x = np.random.uniform(0.25, 0.75)
        y = np.random.uniform(0.25, 0.75)
        centers.append([x, y])
        radii.append(0.06)
        
    centers = np.array(centers[:n], dtype=float)
    radii = np.array(radii[:n], dtype=float)
    return _make_feasible(centers, radii, n)

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Fallback valid packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k * 0.99
    best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    best_radii = np.full(n, r)
    best_score = np.sum(best_radii)
    
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85 and attempts < 15:
        attempts += 1
        centers, radii = _generate_initial_layout(n)
        if attempts > 1:
            # perturb
            centers += np.random.normal(0, 0.02, centers.shape)
            radii += np.random.normal(0, 0.005, radii.shape)
            radii = np.clip(radii, 0.01, 0.3)
            centers, radii = _make_feasible(centers, radii, n)
            
        x0 = np.concatenate([centers.flatten(), radii])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def obj(x):
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad
            
        cons = []
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[3*n + i], 'jac': lambda x, i=i: np.array([1.0 if k == 2*i else (-1.0 if k == 3*n + i else 0.0) for k in range(3*n)])})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[3*n + i], 'jac': lambda x, i=i: np.array([-1.0 if k == 2*i else (-1.0 if k == 3*n + i else 0.0) for k in range(3*n)])})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[3*n + i], 'jac': lambda x, i=i: np.array([1.0 if k == 2*i+1 else (-1.0 if k == 3*n + i else 0.0) for k in range(3*n)])})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[3*n + i], 'jac': lambda x, i=i: np.array([-1.0 if k == 2*i+1 else (-1.0 if k == 3*n + i else 0.0) for k in range(3*n)])})
            
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    return np.sqrt(dx*dx + dy*dy) - (x[3*n+i] + x[3*n+j])
                cons.append({'type': 'ineq', 'fun': dist_ineq})
                
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n
        
        try:
            res = minimize(obj, x0, method='SLSQP', jac=obj_jac, constraints=cons, bounds=bounds, options={'maxiter': 120, 'ftol': 1e-6})
            if res.success or res.nit > 0:
                c_opt = res.x[:2*n].reshape(n, 2)
                r_opt = res.x[2*n:]
                c_opt, r_opt = _make_feasible(c_opt, r_opt, n)
                if _validate(c_opt, r_opt, n):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            pass

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
