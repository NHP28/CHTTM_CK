"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_valid_packing(centers, radii, tol=1e-8):
        # Ensure inside bounds
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = max(radii[i], 1e-5)
        
        # Iteratively push apart overlapping circles and adjust boundaries
        for _ in range(50):
            changed = False
            for i in range(n):
                # Bounds check
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        changed = True
                        if dist < 1e-8:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = diff / dist
                        overlap = min_dist - dist
                        # push apart proportionally
                        centers[i] += dir_vec * (overlap * 0.5)
                        centers[j] -= dir_vec * (overlap * 0.5)
            # Shrink radii slightly if needed
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if dist < sum_r:
                        factor = dist / sum_r
                        radii[i] *= factor * 0.999
                        radii[j] *= factor * 0.999
            if not changed:
                break
        return centers, radii

    def generate_initial_layout(seed):
        rng = np.random.default_rng(seed)
        # Try a few strategies
        strat = seed % 3
        if strat == 0:
            # Hexagonal-ish grid
            cols = int(np.ceil(np.sqrt(n)))
            rows = int(np.ceil(n / cols))
            centers = []
            for r_idx in range(rows):
                y = (r_idx + 0.5) / rows
                offset = 0.5 / cols if (r_idx % 2 == 1) else 0.0
                for c_idx in range(cols):
                    x = (c_idx + 0.5 + offset) / cols
                    if len(centers) < n:
                        centers.append([x, y])
            centers = np.array(centers[:n])
            # Add some jitter
            centers += rng.normal(0, 0.02, centers.shape)
            radii = np.full(n, 0.3 / np.sqrt(n))
        elif strat == 1:
            # Concentric/spiral or random perturbation
            centers = rng.uniform(0.15, 0.85, (n, 2))
            radii = np.full(n, 0.05)
        else:
            # Grid with larger corner/edge variations
            k = int(np.ceil(np.sqrt(n)))
            r_val = 0.4 / k
            centers = np.array([[(2 * i + 1) * (1/(2*k)), (2 * j + 1) * (1/(2*k))] for i in range(k) for j in range(k)][:n])
            centers += rng.normal(0, 0.01, centers.shape)
            radii = np.full(n, r_val)
            
        return get_valid_packing(centers, radii)

    best_packing = None
    best_score = -1.0

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        centers_init, radii_init = generate_initial_layout(seed)
        seed += 1

        # Optimization variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers_init.flatten(), radii_init])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])

        # Constraints
        cons = []
        
        # 1. Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0, etc.
        for i in range(n):
            xi, yi, ri = 2*i, 2*i+1, 2*n+i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n+i]})       # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1 - x[2*n+i] - x[2*i]})   # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n+i]})     # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1 - x[2*n+i] - x[2*i+1]}) # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - 1e-5})         # r_i >= 1e-5

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.hypot(x[2*i] - x[2*j], x[2*i+1] - x[2*j+1]) - (x[2*n+i] + x[2*n+j])
                })

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, 
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                current_score = -res.fun
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape((n, 2))
                r_opt = opt_x[2*n:]
                # Clean up to guarantee strict validity
                c_opt, r_opt = get_valid_packing(c_opt, r_opt)
                current_score = np.sum(r_opt)
                if current_score > best_score:
                    best_score = current_score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is None:
        # Fallback to simple grid if optimization failed completely
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = get_valid_packing(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
