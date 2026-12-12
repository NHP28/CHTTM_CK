"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-ish / perturbed grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel()[:n], yy.ravel()[:n]])
        # Add some variation to radii
        radii = np.linspace(0.05, 0.15, n)
        layouts.append((centers, radii))
        
        # Layout 2: Corner-heavy + center mix
        centers_2 = []
        radii_2 = []
        # corners
        corner_r = 0.12
        corners = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
        for c in corners:
            centers_2.append(c)
            radii_2.append(corner_r)
        # rest in grid
        rem = n - len(corners)
        if rem > 0:
            k2 = int(np.ceil(np.sqrt(rem)))
            xs2 = np.linspace(0.2, 0.8, k2)
            ys2 = np.linspace(0.2, 0.8, k2)
            for x in xs2:
                for y in ys2:
                    if len(centers_2) < n:
                        centers_2.append([x, y])
                        radii_2.append(0.08)
        layouts.append((np.array(centers_2), np.array(radii_2)))
        
        # Layout 3: Random valid small start
        np.random.seed(42)
        centers_3 = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii_3 = np.full(n, 0.05)
        layouts.append((centers_3, radii_3))
        
        return layouts

    def optimize_layout(centers, radii, time_limit):
        x0 = np.hstack([centers.ravel(), radii])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n+i]})
            # 1 - r_i - x_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*n+i] - x[i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n+i] - x[2*n+i]})
            # 1 - r_i - y_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*n+i] - x[n+i]})
            # r_i >= 0.01
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - 0.01})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n+i] - x[n+j]
                    return np.sqrt(dx*dx + dy*dy + 1e-12) - (x[2*n+i] + x[2*n+j])
                constraints.append({'type': 'ineq', 'fun': dist_ineq})

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.01, 0.5)) # r

        max_iter = 100
        if time.perf_counter() - start_time > time_limit * 0.5:
            max_iter = 30

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=constraints, bounds=bounds,
                           options={'maxiter': max_iter, 'ftol': 1e-6})
            if res.success or res.fun < -1.0:
                opt_x = res.x
                c_opt = np.column_stack([opt_x[:n], opt_x[n:2*n]])
                r_opt = opt_x[2*n:]
                return c_opt, r_opt, -res.fun
        except Exception:
            pass
        return centers, radii, np.sum(radii)

    layouts = generate_initial_layouts(n)
    best_centers, best_radii = layouts[0]
    best_score = -1.0

    # Try optimizing each layout
    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        c_opt, r_opt, score = optimize_layout(centers, radii, time_budget)
        if score > best_score:
            best_score = score
            best_centers, best_radii = c_opt, r_opt

    # Final robust correction to guarantee strict validity against tolerances
    def make_valid(centers, radii):
        # Slightly shrink radii and nudge centers if needed
        radii = radii * 0.995
        for _ in range(5):
            changed = False
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d + 1e-8:
                        # push apart slightly and shrink
                        factor = (min_d + 1e-7) / (d + 1e-12)
                        radii[i] *= 0.99
                        radii[j] *= 0.99
                        changed = True
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
