"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def make_valid(centers, radii, n):
    # Ensure all circles are strictly inside the unit square
    for i in range(n):
        x, y = centers[i]
        r = radii[i]
        centers[i, 0] = np.clip(x, r, 1.0 - r)
        centers[i, 1] = np.clip(y, r, 1.0 - r)
    
    # Resolve overlaps iteratively and shrink/expand slightly to guarantee feasibility
    for _ in range(30):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[j, 0] - centers[i, 0]
                dy = centers[j, 1] - centers[i, 1]
                dist = np.sqrt(dx*dx + dy*dy)
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    changed = True
                    if dist < 1e-9:
                        # perturb slightly
                        centers[j] += 1e-4 * np.random.randn(2)
                        continue
                    overlap = min_dist - dist
                    # Move apart proportionally
                    factor = 0.5 * overlap / dist
                    centers[i] -= np.array([dx, dy]) * factor
                    centers[j] += np.array([dx, dy]) * factor
        # Clip again
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
        if not changed:
            break

    # Final safe shrinkage to satisfy strict tolerance (1e-9)
    for i in range(n):
        r = radii[i]
        x, y = centers[i]
        max_r = min(x, 1.0 - x, y, 1.0 - y)
        if r > max_r:
            radii[i] = max_r * 0.999999
            r = radii[i]
        for j in range(n):
            if i == j:
                continue
            dx = centers[j, 0] - x
            dy = centers[j, 1] - y
            dist = np.sqrt(dx*dx + dy*dy)
            if dist < radii[i] + radii[j]:
                # reduce radii[i] slightly
                needed_sum = dist * 0.99999999
                if radii[i] + radii[j] > needed_sum:
                    scale = needed_sum / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
    return centers, radii

def get_initial_layout(n, seed):
    np.random.seed(seed)
    # Strategy based on seed:
    # 0: corner-heavy / perimeter-focused + center
    # 1: perturbed hex-like grid
    # 2: concentric / ring + center
    # 3: random valid initialization
    
    if seed % 3 == 0:
        # Corner & edge bias with some inner points
        centers = []
        # Corners
        centers.append([0.15, 0.15])
        centers.append([0.85, 0.15])
        centers.append([0.15, 0.85])
        centers.append([0.85, 0.85])
        # Edges
        centers.append([0.5, 0.1])
        centers.append([0.5, 0.9])
        centers.append([0.1, 0.5])
        centers.append([0.9, 0.5])
        # Center
        centers.append([0.5, 0.5])
        
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(centers[:n])
        radii = np.ones(n) * 0.08
    elif seed % 3 == 1:
        # Hex-like grid
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.15, 0.85, k)
        ys = np.linspace(0.15, 0.85, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel(), yy.ravel()])
        # shift odd rows
        for i in range(len(centers)):
            if (i // k) % 2 == 1:
                centers[i, 0] += 0.05
        centers += np.random.normal(0, 0.02, centers.shape)
        centers = centers[:n]
        radii = np.ones(n) * 0.07
    else:
        # Random valid-ish
        centers = np.random.uniform(0.2, 0.8, (n, 2))
        radii = np.ones(n) * 0.06

    return make_valid(centers, radii, n)

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers = None
    best_radii = None
    best_score = -1.0
    
    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        centers_init, radii_init = get_initial_layout(n, seed)
        seed += 1
        
        x0 = np.hstack([centers_init.ravel(), radii_init])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            radii = x[2*n:]
            return -np.sum(radii)
        
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        # x_i - r_i >= 0  =>  x_i - r_i >= 0
        # 1 - x_i - r_i >= 0
        # y_i - r_i >= 0
        # 1 - y_i - r_i >= 0
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
            # r_i > 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.001})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # (x_j - x_i)^2 + (y_j - y_i)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def non_overlap(x, i=i, j=j):
                    dx = x[j] - x[i]
                    dy = x[n + j] - x[n + i]
                    dist_sq = dx*dx + dy*dy
                    min_r = x[2*n + i] + x[2*n + j]
                    return dist_sq - min_r*min_r
                constraints.append({'type': 'ineq', 'fun': non_overlap})

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=constraints,
                           options={'maxiter': 150, 'ftol': 1e-6})
            
            if res.success or res.fun < 0:
                centers = res.x[:2*n].reshape((n, 2))
                radii = res.x[2*n:]
                centers, radii = make_valid(centers, radii, n)
                score = np.sum(radii)
                if score > best_score:
                    best_score = score
                    best_centers = centers
                    best_radii = radii
        except Exception:
            pass

    if best_centers is None:
        # Fallback to simple grid if optimization failed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii, n)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
