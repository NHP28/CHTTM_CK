"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        # Enforce boundary constraints
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = max(radii[i], 1e-6)
        
        # Enforce pairwise non-overlap
        for _ in range(5):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    r_sum = radii[i] + radii[j]
                    if d < r_sum:
                        scale = d / r_sum if r_sum > 0 else 1.0
                        radii[i] *= scale * 0.999
                        radii[j] *= scale * 0.999
                        changed = True
            if not changed:
                break
        return centers, radii

    def generate_initial_layout(seed):
        np.random.seed(seed)
        # Try different strategic seeds or configurations
        # E.g., perturbed grid or random with larger sizes in corners
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / (k + 1)
        centers = []
        radii = []
        
        # Corner/edge biases
        for i in range(k):
            for j in range(k):
                if len(centers) >= n:
                    break
                x = (i + 0.5 + np.random.uniform(-0.1, 0.1)) / k
                y = (j + 0.5 + np.random.uniform(-0.1, 0.1)) / k
                x = np.clip(x, 0.1, 0.9)
                y = np.clip(y, 0.1, 0.9)
                centers.append([x, y])
                # Make corner circles potentially larger
                dist_corner = min(x, 1-x, y, 1-y)
                radii.append(r_base * (1.2 if dist_corner < 0.2 else 1.0))
        
        while len(centers) < n:
            x = np.random.uniform(0.1, 0.9)
            y = np.random.uniform(0.1, 0.9)
            centers.append([x, y])
            radii.append(r_base)
            
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        return make_valid(centers, radii)

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Optimization bounds and constraints
    bounds = []
    for _ in range(n):
        bounds.append((0.0, 1.0)) # x
    for _ in range(n):
        bounds.append((0.0, 1.0)) # y
    for _ in range(n):
        bounds.append((1e-5, 0.5)) # r

    def objective(vars_flat):
        radii = vars_flat[2*n:3*n]
        return -np.sum(radii)

    def constraints_func(vars_flat):
        centers = vars_flat[:2*n].reshape((n, 2))
        radii = vars_flat[2*n:3*n]
        
        cons = []
        # Boundary constraints: r <= x <= 1-r => x - r >= 0, 1 - x - r >= 0
        for i in range(n):
            x, y = centers[i]
            r = radii[i]
            cons.append(x - r)
            cons.append(1.0 - x - r)
            cons.append(y - r)
            cons.append(1.0 - y - r)
            cons.append(r - 1e-6)

        # Overlap constraints: dist(i, j) >= r_i + r_j => dist^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist_sq = dx*dx + dy*dy
                r_sum = radii[i] + radii[j]
                cons.append(dist_sq - r_sum * r_sum)

        return np.array(cons)

    iteration = 0
    while time.perf_counter() - start_time < time_budget - 0.2:
        c_init, r_init = generate_initial_layout(iteration)
        vars_init = np.concatenate([c_init.flatten(), r_init])

        try:
            res = minimize(
                objective,
                vars_init,
                method='SLSQP',
                bounds=bounds,
                constraints={'type': 'ineq', 'fun': constraints_func},
                options={'maxiter': 60, 'ftol': 1e-4}
            )
            if res.success or res.fun < 0:
                centers_opt = res.x[:2*n].reshape((n, 2))
                radii_opt = res.x[2*n:3*n]
                centers_opt, radii_opt = make_valid(centers_opt, radii_opt)
                
                # Verify validity strictly
                valid = True
                score = np.sum(radii_opt)
                for i in range(n):
                    x, y = centers_opt[i]
                    r = radii_opt[i]
                    if r <= 0 or x - r < -1e-9 or x + r > 1 + 1e-9 or y - r < -1e-9 or y + r > 1 + 1e-9:
                        valid = False
                        break
                if valid:
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.linalg.norm(centers_opt[i] - centers_opt[j])
                            if d < radii_opt[i] + radii_opt[j] - 1e-9:
                                valid = False
                                break
                        if not valid:
                            break

                if valid and score > best_score:
                    best_score = score
                    best_centers = centers_opt.copy()
                    best_radii = radii_opt.copy()
        except Exception:
            pass

        iteration += 1
        if iteration > 15:
            break

    if best_centers is None:
        # Fallback to simple grid if optimization didn't succeed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(i + 0.5) / k, (j + 0.5) / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
