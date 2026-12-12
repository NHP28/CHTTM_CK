"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout(seed_idx):
        rng = np.random.default_rng(seed_idx)
        # Try a few different strategies based on seed_idx
        if seed_idx == 0:
            # Hexagonal-like grid
            rows = int(np.ceil(np.sqrt(n)))
            cols = int(np.ceil(n / rows))
            xs = np.linspace(0.1, 0.9, cols)
            ys = np.linspace(0.1, 0.9, rows)
            xx, yy = np.meshgrid(xs, ys)
            centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
            # Add some jitter
            centers += rng.normal(0, 0.02, centers.shape)
        elif seed_idx % 3 == 1:
            # Concentric/ring style or random with large spread
            centers = rng.uniform(0.15, 0.85, size=(n, 2))
        else:
            # Cluster corners/edges
            centers = rng.uniform(0.1, 0.9, size=(n, 2))
            # Push some towards boundaries
            mask = rng.integers(0, 4, size=n)
            for i in range(n):
                if mask[i] == 0: centers[i, 0] = rng.uniform(0.05, 0.2)
                elif mask[i] == 1: centers[i, 0] = rng.uniform(0.8, 0.95)
                elif mask[i] == 2: centers[i, 1] = rng.uniform(0.05, 0.2)
                elif mask[i] == 3: centers[i, 1] = rng.uniform(0.8, 0.95)

        # Initial small radii
        radii = np.full(n, 0.05)
        # Ensure inside bounds initially
        for i in range(n):
            radii[i] = min(0.15, centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = max(radii[i], 0.01)
        return centers, radii

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.ravel(), radii])

    def vector_to_pack(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    best_score = -1.0
    best_centers, best_radii = None, None

    # Fallback valid packing
    k = int(np.ceil(np.sqrt(n)))
    r_fallback = 0.45 / k
    fb_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    fb_radii = np.full(n, r_fallback * 0.9)
    best_score = np.sum(fb_radii)
    best_centers, best_radii = fb_centers, fb_radii

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        if seed > 10:
            break
        centers_init, radii_init = generate_initial_layout(seed)
        x0 = pack_to_vector(centers_init, radii_init)

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            radii = x[2*n:]
            return -np.sum(radii)

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        constraints = []

        # 1. Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        # x_i - r_i >= 0, 1 - x_i - r_i >= 0
        def bound_constraint(x):
            centers, radii = vector_to_pack(x)
            res = []
            for i in range(n):
                res.append(centers[i, 0] - radii[i])
                res.append(1.0 - centers[i, 0] - radii[i])
                res.append(centers[i, 1] - radii[i])
                res.append(1.0 - centers[i, 1] - radii[i])
                res.append(radii[i] - 1e-5) # radius > 0
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': bound_constraint})

        # 2. Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        def pair_constraint(x):
            centers, radii = vector_to_pack(x)
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    res.append(dist - (radii[i] + radii[j]))
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': pair_constraint})

        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=constraints,
                           bounds=bounds, options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < -best_score:
                centers, radii = vector_to_pack(res.x)
                # Verify and repair constraints strictly
                score = np.sum(radii)
                if score > best_score:
                    # Check validity precisely
                    valid = True
                    for i in range(n):
                        if radii[i] <= 0 or centers[i, 0] < radii[i] or centers[i, 0] > 1 - radii[i] or \
                           centers[i, 1] < radii[i] or centers[i, 1] > 1 - radii[i]:
                            valid = False
                            break
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-8:
                                    valid = False
                                    break
                            if not valid: break
                    if valid:
                        best_score = score
                        best_centers, best_radii = centers.copy(), radii.copy()
        except Exception:
            pass

        seed += 1

    # Final safety shrinking to guarantee strict validity
    for i in range(n):
        best_radii[i] = min(best_radii[i], best_centers[i, 0], 1 - best_centers[i, 0],
                            best_centers[i, 1], 1 - best_centers[i, 1])
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(best_centers[i] - best_centers[j])
            r_sum = best_radii[i] + best_radii[j]
            if d < r_sum:
                factor = d / r_sum * 0.99999999
                best_radii[i] *= factor
                best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
