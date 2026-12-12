"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def make_valid(centers, radii, n):
    """Ensure all circles are strictly inside the unit square and do not overlap."""
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    # Iterative tightening of overlap constraints
    for _ in range(50):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                diff = centers[i] - centers[j]
                dist = np.linalg.norm(diff)
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    if dist < 1e-12:
                        direction = np.array([1.0, 0.0])
                    else:
                        direction = diff / dist
                    overlap = min_dist - dist
                    # Move apart
                    centers[i] += 0.5 * overlap * direction
                    centers[j] -= 0.5 * overlap * direction
                    changed = True
            # Box constraints
            centers[i] = np.maximum(centers[i], radii[i])
            centers[i] = np.minimum(centers[i], 1.0 - radii[i])
        if not changed:
            break
    return centers, radii

def get_initial_candidates(n):
    candidates = []
    
    # Candidate 1: Mixed radii grid / perturbation
    k = int(np.ceil(np.sqrt(n)))
    coords = []
    r_init = []
    for i in range(k):
        for j in range(k):
            if len(coords) < n:
                x = (2 * i + 1) / (2 * k)
                y = (2 * j + 1) / (2 * k)
                coords.append([x, y])
                # Make some larger and some smaller
                if (i + j) % 3 == 0:
                    r_init.append(0.5 / k * 1.3)
                else:
                    r_init.append(0.5 / k * 0.8)
    centers = np.array(coords[:n])
    radii = np.array(r_init[:n])
    centers, radii = make_valid(centers, radii, n)
    candidates.append((centers, radii))

    # Candidate 2: Hexagonal-ish layout
    coords = []
    r_init = []
    rows = int(np.ceil(np.sqrt(n * 1.2)))
    count = 0
    for r_idx in range(rows):
        cols = rows if r_idx % 2 == 0 else rows - 1
        for c_idx in range(cols):
            if count >= n:
                break
            x = (c_idx + 0.5 * (r_idx % 2) + 0.5) / rows
            y = (r_idx + 0.5) / rows * 0.866
            coords.append([x, y])
            radii_val = 0.4 / rows
            if count % 4 == 0:
                radii_val *= 1.4
            r_init.append(radii_val)
            count += 1
        if count >= n:
            break
    if len(coords) < n:
        while len(coords) < n:
            coords.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            r_init.append(0.03)
    centers = np.array(coords[:n])
    radii = np.array(r_init[:n])
    centers, radii = make_valid(centers, radii, n)
    candidates.append((centers, radii))

    # Candidate 3: Corner / edge large circles + interior smaller
    centers_list = []
    radii_list = []
    # Corners
    corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85], [0.5, 0.15], [0.5, 0.85], [0.15, 0.5], [0.85, 0.5]]
    for c in corners[:min(n, len(corners))]:
        centers_list.append(c)
        radii_list.append(0.12)
    while len(centers_list) < n:
        centers_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        radii_list.append(0.05)
    centers = np.array(centers_list[:n])
    radii = np.array(radii_list[:n])
    centers, radii = make_valid(centers, radii, n)
    candidates.append((centers, radii))

    return candidates

def optimize_packing(centers_init, radii_init, n, time_limit):
    start_time = time.perf_counter()
    
    # Flatten: [x0, y0, ..., xn-1, yn-1, r0, ..., rn-1]
    x0 = np.concatenate([centers_init.flatten(), radii_init])
    
    # Objective: maximize sum of radii => minimize negative sum of radii
    def objective(x):
        return -np.sum(x[2*n:])
    
    def jacobian(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    # Constraints
    constraints = []
    
    # 1. Non-overlap constraints: dist(i, j) >= r_i + r_j => dist^2 - (r_i + r_j)^2 >= 0
    for i in range(n):
        for j in range(i + 1, n):
            def make_dist_constraint(i, j):
                def constraint_fun(x):
                    xi, yi = x[2*i], x[2*i+1]
                    xj, yj = x[2*j], x[2*j+1]
                    ri, rj = x[2*n+i], x[2*n+j]
                    dx = xi - xj
                    dy = yi - yj
                    return dx*dx + dy*dy - (ri + rj)**2
                def constraint_jac(x):
                    xi, yi = x[2*i], x[2*i+1]
                    xj, yj = x[2*j], x[2*j+1]
                    ri, rj = x[2*n+i], x[2*n+j]
                    dx = xi - xj
                    dy = yi - yj
                    grad = np.zeros_like(x)
                    grad[2*i] = 2 * dx
                    grad[2*i+1] = 2 * dy
                    grad[2*j] = -2 * dx
                    grad[2*j+1] = -2 * dy
                    grad[2*n+i] = -2 * (ri + rj)
                    grad[2*n+j] = -2 * (ri + rj)
                    return grad
                return {'type': 'ineq', 'fun': constraint_fun, 'jac': constraint_jac}
            constraints.append(make_dist_constraint(i, j))

    # 2. Box containment constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
    for i in range(n):
        def make_box_constraints(i):
            def f1(x): return x[2*i] - x[2*n+i] # x_i >= r_i
            def j1(x):
                g = np.zeros_like(x)
                g[2*i] = 1.0
                g[2*n+i] = -1.0
                return g
            def f2(x): return 1.0 - x[2*i] - x[2*n+i] # x_i <= 1 - r_i
            def j2(x):
                g = np.zeros_like(x)
                g[2*i] = -1.0
                g[2*n+i] = -1.0
                return g
            def f3(x): return x[2*i+1] - x[2*n+i] # y_i >= r_i
            def j3(x):
                g = np.zeros_like(x)
                g[2*i+1] = 1.0
                g[2*n+i] = -1.0
                return g
            def f4(x): return 1.0 - x[2*i+1] - x[2*n+i] # y_i <= 1 - r_i
            def j4(x):
                g = np.zeros_like(x)
                g[2*i+1] = -1.0
                g[2*n+i] = -1.0
                return g
            return [
                {'type': 'ineq', 'fun': f1, 'jac': j1},
                {'type': 'ineq', 'fun': f2, 'jac': j2},
                {'type': 'ineq', 'fun': f3, 'jac': j3},
                {'type': 'ineq', 'fun': f4, 'jac': j4},
            ]
        constraints.extend(make_box_constraints(i))

    # Bounds: radii >= 1e-5, centers in [0, 1]
    bounds = [(0.0, 1.0) for _ in range(2*n)] + [(1e-5, 0.5) for _ in range(n)]

    # Make sure initial point is strictly feasible
    centers_f, radii_f = make_valid(x0[:2*n].reshape(n, 2), x0[2*n:], n)
    x0 = np.concatenate([centers_f.flatten(), radii_f])

    max_time_left = time_limit - (time.perf_counter() - start_time)
    if max_time_left <= 0.1:
        return centers_f, radii_f

    try:
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            jac=jacobian,
            constraints=constraints,
            bounds=bounds,
            options={'maxiter': 100, 'ftol': 1e-6, 'disp': False}
        )
        if res.success or res.fun < 0:
            opt_x = res.x
            c_opt = opt_x[:2*n].reshape(n, 2)
            r_opt = opt_x[2*n:]
            c_opt, r_opt = make_valid(c_opt, r_opt, n)
            return c_opt, r_opt
    except Exception:
        pass

    return centers_f, radii_f

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    candidates = get_initial_candidates(n)
    
    best_centers, best_radii = candidates[0]
    best_score = np.sum(best_radii)
    
    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        time_left = time_budget - (time.perf_counter() - start_time)
        c_opt, r_opt = optimize_packing(centers_init, radii_init, n, time_left)
        score = np.sum(r_opt)
        if score > best_score:
            best_score = score
            best_centers, best_radii = c_opt, r_opt

    # Extra perturbation search if time permits
    while time.perf_counter() - start_time < time_budget * 0.85:
        noise = np.random.normal(0, 0.02, best_centers.shape)
        pert_centers = np.clip(best_centers + noise, best_radii[:, None], 1.0 - best_radii[:, None])
        pert_radii = best_radii * np.random.uniform(0.95, 1.05, n)
        pert_centers, pert_radii = make_valid(pert_centers, pert_radii, n)
        time_left = time_budget - (time.perf_counter() - start_time)
        c_opt, r_opt = optimize_packing(pert_centers, pert_radii, n, time_left)
        score = np.sum(r_opt)
        if score > best_score:
            best_score = score
            best_centers, best_radii = c_opt, r_opt

    # Final safety scaling to ensure strict validity
    best_centers, best_radii = make_valid(best_centers, best_radii, n)
    for _ in range(10):
        # shrink slightly to guarantee no floating-point overlaps
        best_radii *= 0.9999
        best_centers, best_radii = make_valid(best_centers, best_radii, n)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
