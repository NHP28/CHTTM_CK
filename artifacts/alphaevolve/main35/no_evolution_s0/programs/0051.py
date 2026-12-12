"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_constraints(n):
        cons = []
        # Non-overlapping constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_constraint(i, j):
                    return {
                        'type': 'ineq',
                        'fun': lambda x: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n+i] + x[2*n+j]),
                        'jac': lambda x: make_overlap_jac(x, i, j, n)
                    }
                cons.append(make_overlap_constraint(i, j))
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            def make_bound_x_low(i):
                return {'type': 'ineq', 'fun': lambda x: x[2*i] - x[2*n+i], 'jac': lambda x: make_bound_x_low_jac(x, i, n)}
            def make_bound_x_high(i):
                return {'type': 'ineq', 'fun': lambda x: 1 - x[2*n+i] - x[2*i], 'jac': lambda x: make_bound_x_high_jac(x, i, n)}
            def make_bound_y_low(i):
                return {'type': 'ineq', 'fun': lambda x: x[2*i+1] - x[2*n+i], 'jac': lambda x: make_bound_y_low_jac(x, i, n)}
            def make_bound_y_high(i):
                return {'type': 'ineq', 'fun': lambda x: 1 - x[2*n+i] - x[2*i+1], 'jac': lambda x: make_bound_y_high_jac(x, i, n)}
            cons.extend([make_bound_x_low(i), make_bound_x_high(i), make_bound_y_low(i), make_bound_y_high(i)])
        return cons

    def make_overlap_jac(x, i, j, n):
        jac = np.zeros(3 * n)
        xi, yi, ri = x[2*i], x[2*i+1], x[2*n+i]
        xj, yj, rj = x[2*j], x[2*j+1], x[2*n+j]
        dx, dy = xi - xj, yi - yj
        dist = np.sqrt(dx**2 + dy**2)
        if dist < 1e-12:
            dist = 1e-12
        dx_dist, dy_dist = dx / dist, dy / dist
        jac[2*i] = dx_dist
        jac[2*i+1] = dy_dist
        jac[2*j] = -dx_dist
        jac[2*j+1] = -dy_dist
        jac[2*n+i] = -1.0
        jac[2*n+j] = -1.0
        return jac

    def make_bound_x_low_jac(x, i, n):
        jac = np.zeros(3 * n)
        jac[2*i] = 1.0
        jac[2*n+i] = -1.0
        return jac

    def make_bound_x_high_jac(x, i, n):
        jac = np.zeros(3 * n)
        jac[2*i] = -1.0
        jac[2*n+i] = -1.0
        return jac

    def make_bound_y_low_jac(x, i, n):
        jac = np.zeros(3 * n)
        jac[2*i+1] = 1.0
        jac[2*n+i] = -1.0
        return jac

    def make_bound_y_high_jac(x, i, n):
        jac = np.zeros(3 * n)
        jac[2*i+1] = -1.0
        jac[2*n+i] = -1.0
        return jac

    cons = get_constraints(n)
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

    def objective(x):
        return -np.sum(x[2*n:])

    def objective_jac(x):
        jac = np.zeros(3 * n)
        jac[2*n:] = -1.0
        return jac

    def generate_initial_guess(n):
        # Generate some varied layout seeds
        # E.g., corners, edges, and inner points
        centers = []
        radii = []
        
        # Place 4 corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(0.12)
            
        # Place some edge points
        edges = [[0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88]]
        for c in edges:
            if len(centers) < n:
                centers.append(c)
                radii.append(0.10)
                
        # Fill the rest randomly or grid-like
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.06)
            
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        return np.concatenate([centers.flatten(), radii])

    best_score = -1.0
    best_centers = None
    best_radii = None

    # Time-bounded multi-start loop
    iterations = 0
    while time.perf_counter() - start_time < time_budget * 0.85 and iterations < 15:
        iterations += 1
        x0 = generate_initial_guess(n)
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_jac,
                constraints=cons,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                current_score = -res.fun
                if current_score > best_score:
                    # Validate constraints strictly
                    x = res.x
                    centers_cand = x[:2*n].reshape((n, 2))
                    radii_cand = x[2*n:]
                    
                    # Verify validity
                    valid = True
                    for i in range(n):
                        r = radii_cand[i]
                        cx, cy = centers_cand[i]
                        if r <= 0 or cx < r - 1e-9 or cx > 1 - r + 1e-9 or cy < r - 1e-9 or cy > 1 - r + 1e-9:
                            valid = False
                            break
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                dist = np.linalg.norm(centers_cand[i] - centers_cand[j])
                                if dist < radii_cand[i] + radii_cand[j] - 1e-9:
                                    valid = False
                                    break
                            if not valid:
                                break
                                
                    if valid and current_score > best_score:
                        best_score = current_score
                        best_centers = centers_cand.copy()
                        best_radii = radii_cand.copy()
        except Exception:
            pass

    if best_centers is not None:
        # Final safe shrink to guarantee strict validity
        for _ in range(3):
            for i in range(n):
                r = best_radii[i]
                cx, cy = best_centers[i]
                best_radii[i] = min(r, cx, 1 - cx, cy, 1 - cy)
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(best_centers[i] - best_centers[j])
                    sum_r = best_radii[i] + best_radii[j]
                    if dist < sum_r:
                        factor = dist / sum_r * 0.999999999
                        best_radii[i] *= factor
                        best_radii[j] *= factor
        return best_centers, best_radii

    # Fallback to a safe grid packing if optimization didn't yield anything
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k * 0.99
    centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
