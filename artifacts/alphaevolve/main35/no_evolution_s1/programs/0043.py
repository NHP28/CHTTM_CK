"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout():
        # Heuristic layout: corners, edges, and interior
        centers = []
        radii = []
        
        # 4 corners
        corner_r = 0.08
        corners = [
            [corner_r, corner_r],
            [1 - corner_r, corner_r],
            [corner_r, 1 - corner_r],
            [1 - corner_r, 1 - corner_r]
        ]
        for c in corners:
            centers.append(c)
            radii.append(corner_r)
            
        # Edges
        edge_r = 0.065
        edges = [
            [0.5, edge_r],
            [edge_r, 0.5],
            [1 - edge_r, 0.5],
            [0.5, 1 - edge_r],
            [0.25, edge_r],
            [0.75, edge_r],
            [edge_r, 0.25],
            [edge_r, 0.75],
            [1 - edge_r, 0.25],
            [1 - edge_r, 0.75],
            [0.25, 1 - edge_r],
            [0.75, 1 - edge_r],
        ]
        for c in edges:
            centers.append(c)
            radii.append(edge_r)
            
        # Center/remaining
        rem = n - len(centers)
        grid_k = int(np.ceil(np.sqrt(rem)))
        r_rem = 0.05
        xs = np.linspace(0.3, 0.7, grid_k)
        ys = np.linspace(0.3, 0.7, grid_k)
        for x in xs:
            for y in ys:
                if len(centers) < n:
                    centers.append([x, y])
                    radii.append(r_rem)
                    
        return np.array(centers[:n], dtype=float), np.array(radii[:n], dtype=float)

    def optimize_layout(init_centers, init_radii, max_iter=80):
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        
        # 1. Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if j == 2*i else (-1.0 if j == 2*n+i else 0.0) for j in range(3*n)])})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if j == 2*i else (-1.0 if j == 2*n+i else 0.0) for j in range(3*n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if j == 2*i+1 else (-1.0 if j == 2*n+i else 0.0) for j in range(3*n)])})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if j == 2*i+1 else (-1.0 if j == 2*n+i else 0.0) for j in range(3*n)])})
            # r_i >= 1e-4
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - 1e-4,
                         'jac': lambda x, i=i: np.array([1.0 if j == 2*n+i else 0.0 for j in range(3*n)])})

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def non_overlap(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    return dist - (x[2*n+i] + x[2*n+j])
                
                def non_overlap_jac(x, i=i, j=j):
                    grad = np.zeros(3*n)
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    if dist > 1e-10:
                        grad[2*i] = dx / dist
                        grad[2*i+1] = dy / dist
                        grad[2*j] = -dx / dist
                        grad[2*j+1] = -dy / dist
                    grad[2*n+i] = -1.0
                    grad[2*n+j] = -1.0
                    return grad
                
                cons.append({'type': 'ineq', 'fun': non_overlap, 'jac': non_overlap_jac})

        options = {'maxiter': max_iter, 'ftol': 1e-6, 'disp': False}
        res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=cons, options=options)
        
        if res.success or res.fun < 0:
            opt_x = res.x
            centers = np.column_stack((opt_x[:2*n:2], opt_x[1:2*n:2]))
            radii = opt_x[2*n:]
            return centers, radii
        return init_centers, init_radii

    def make_valid(centers, radii):
        # Shrink radii slightly and enforce all box and non-overlap constraints rigorously
        radii = radii.copy()
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
        
        for _ in range(10):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        excess = s - d
                        radii[i] -= excess * 0.55
                        radii[j] -= excess * 0.55
                        changed = True
            for i in range(n):
                radii[i] = max(radii[i], 1e-5)
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = generate_initial_layout()
    best_centers, best_radii = make_valid(best_centers, best_radii)
    best_score = np.sum(best_radii)

    # Multi-start loop
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        centers_init, radii_init = generate_initial_layout()
        # Add random perturbation
        if attempts > 0:
            centers_init += np.random.uniform(-0.03, 0.03, centers_init.shape)
            centers_init = np.clip(centers_init, 0.1, 0.9)
            
        try:
            c_opt, r_opt = optimize_layout(centers_init, radii_init, max_iter=50 + attempts * 10)
            c_opt, r_opt = make_valid(c_opt, r_opt)
            score = np.sum(r_opt)
            if score > best_score:
                best_score = score
                best_centers, best_radii = c_opt, r_opt
        except Exception:
            pass
        
        attempts += 1
        if attempts > 5:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
