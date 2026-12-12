"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Check overlaps
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist < min_dist - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
        # Iterative repulsion / shrinking to ensure strict validity
        for _ in range(50):
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
            violation = min_dist - dist
            max_vio = np.max(violation)
            if max_vio <= 1e-12:
                break
            # Shrink radii slightly
            radii *= 0.999
            # Also push apart overlapping pairs slightly
            mask = violation > 0
            if np.any(mask):
                for i in range(n):
                    for j in range(i+1, n):
                        if violation[i, j] > 0:
                            d = dist[i, j]
                            if d > 1e-8:
                                dir_vec = diff[i, j] / d
                                shift = (violation[i, j] + 1e-6) * 0.5
                                centers[i] += dir_vec * shift
                                centers[j] -= dir_vec * shift
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # Layout 1: Grid with varying sizes (larger corners/center)
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        # Make corners larger
        for i in range(n):
            x, y = centers[i]
            dist_center = max(abs(x - 0.5), abs(y - 0.5))
            radii[i] = max(0.02, 0.22 - 0.15 * dist_center)
        layouts.append((centers, radii))

        # Layout 2: Hexagonal-ish perturbation
        centers2 = centers.copy()
        for i in range(n):
            if i % 2 == 1:
                centers2[i, 0] += 0.02
        radii2 = np.full(n, 0.08)
        layouts.append((centers2, radii2))

        # Layout 3: Random valid starting points with diverse radii
        np.random.seed(42)
        for _ in range(3):
            c = np.random.uniform(0.1, 0.9, size=(n, 2))
            r_rand = np.random.uniform(0.03, 0.12, size=n)
            layouts.append((c, r_rand))

        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = generate_initial_layouts()
    
    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        # Optimize using SLSQP
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
            
        def grad_objective(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        # 1. Bounds for box: r <= x <= 1-r, r <= y <= 1-r, r >= 0.01
        cons = []
        
        # Box constraints
        def bound_constraint_lb_x(x):
            return x[:n] - x[2*n:]
        def bound_constraint_ub_x(x):
            return (1.0 - x[2*n:]) - x[:n]
        def bound_constraint_lb_y(x):
            return x[n:2*n] - x[2*n:]
        def bound_constraint_ub_y(x):
            return (1.0 - x[2*n:]) - x[n:2*n]
        def radius_lb(x):
            return x[2*n:] - 0.01

        cons.append({'type': 'ineq', 'fun': bound_constraint_lb_x})
        cons.append({'type': 'ineq', 'fun': bound_constraint_ub_x})
        cons.append({'type': 'ineq', 'fun': bound_constraint_lb_y})
        cons.append({'type': 'ineq', 'fun': bound_constraint_ub_y})
        cons.append({'type': 'ineq', 'fun': radius_lb})

        # Non-overlap constraints
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        
        def overlap_constraint(x):
            res = np.zeros(len(pairs))
            centers_c = x[:2*n].reshape(n, 2)
            radii_c = x[2*n:]
            for idx, (i, j) in enumerate(pairs):
                dist_sq = np.sum((centers_c[i] - centers_c[j])**2)
                min_r = radii_c[i] + radii_c[j]
                res[idx] = dist_sq - min_r**2
            return res

        cons.append({'type': 'ineq', 'fun': overlap_constraint})

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=grad_objective,
                constraints=cons,
                options={'maxiter': 100, 'ftol': 1e-4}
            )
            if res.success or res.fun < 0:
                opt_centers = res.x[:2*n].reshape(n, 2)
                opt_radii = res.x[2*n:]
                opt_centers, opt_radii = make_valid(opt_centers, opt_radii)
                if is_valid(opt_centers, opt_radii):
                    score = np.sum(opt_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = opt_centers.copy()
                        best_radii = opt_radii.copy()
        except Exception:
            pass

    # Fallback if optimization didn't produce anything valid
    if best_centers is None or not is_valid(best_centers, best_radii):
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
