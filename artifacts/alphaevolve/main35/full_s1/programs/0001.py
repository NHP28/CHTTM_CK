"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse starting configurations
    candidates = []

    # 1. Hexagonal/Triangular lattice based layout
    def get_hex_layout(scale=1.0):
        centers = []
        radii = []
        # Try a few rows
        rows = int(np.sqrt(n)) + 1
        cols = int(np.sqrt(n)) + 1
        # Let's use a systematic heuristic for n=26
        # A mix of sizes: large in corners, medium in edges, smaller in center
        # Or standard grid with slight perturbation
        k = int(np.ceil(np.sqrt(n)))
        r = 0.48 / (k + 1)
        c = []
        rad = []
        for i in range(k):
            for j in range(k):
                if len(c) < n:
                    x = (i + 0.5) / k
                    y = (j + 0.5) / k
                    c.append([x, y])
                    # vary radii slightly to allow higher density
                    # larger near center or corners
                    dist_center = np.hypot(x - 0.5, y - 0.5)
                    rad.append(r * (1.0 + 0.2 * (0.5 - dist_center)))
        return np.array(c[:n]), np.array(rad[:n])

    # 2. Concentric circles / spiral or randomized diverse radii
    np.random.seed(42)
    
    def generate_random_layout():
        # Generate random centers, keep valid distance
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii = np.random.uniform(0.04, 0.12, size=(n,))
        return centers, radii

    c_base, r_base = get_hex_layout()
    candidates.append((c_base, r_base))

    for _ in range(5):
        c_rand, r_rand = generate_random_layout()
        candidates.append((c_rand, r_rand))

    best_packing = None
    best_score = -1.0

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break

        # Flatten variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers_init.flatten(), radii_init.flatten()])

        # Bounds: x, y in [r_i, 1-r_i], r in [0.01, 0.5]
        bounds = []
        for i in range(n):
            bounds.append((0.01, 0.99)) # x_i bounds placeholder, updated dynamically or kept safe
            bounds.append((0.01, 0.99)) # y_i bounds
        for i in range(n):
            bounds.append((0.01, 0.45)) # r_i bounds

        # Constraints
        # 1. Box constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
        def constraint_box(v):
            centers = v[:2*n].reshape((n, 2))
            radii = v[2*n:]
            res = []
            for i in range(n):
                res.append(centers[i, 0] - radii[i])
                res.append(1.0 - radii[i] - centers[i, 0])
                res.append(centers[i, 1] - radii[i])
                res.append(1.0 - radii[i] - centers[i, 1])
            return np.array(res)

        def constraint_overlap(v):
            centers = v[:2*n].reshape((n, 2))
            radii = v[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    res.append(d - (radii[i] + radii[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_box},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(v):
            radii = v[2*n:]
            return -np.sum(radii)

        # Optimization with SLSQP
        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons, 
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                v_opt = res.x
                c_opt = v_opt[:2*n].reshape((n, 2))
                r_opt = v_opt[2*n:]
                
                # Make strictly feasible by slight shrinkage
                r_opt = np.maximum(r_opt, 0.001)
                # Check feasibility and adjust
                for _ in range(5):
                    feasible = True
                    for i in range(n):
                        if c_opt[i, 0] - r_opt[i] < 0 or c_opt[i, 0] + r_opt[i] > 1 or \
                           c_opt[i, 1] - r_opt[i] < 0 or c_opt[i, 1] + r_opt[i] > 1:
                            feasible = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(c_opt[i] - c_opt[j]) < r_opt[i] + r_opt[j] - 1e-11:
                                feasible = False
                    if feasible:
                        break
                    r_opt *= 0.995

                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        centers, radii = best_packing
    else:
        # Fallback to initial grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)

    # Final verification and safety margin clamp
    for _ in range(10):
        valid = True
        for i in range(n):
            if centers[i, 0] - radii[i] < 0 or centers[i, 0] + radii[i] > 1 or \
               centers[i, 1] - radii[i] < 0 or centers[i, 1] + radii[i] > 1:
                valid = False
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-12:
                    valid = False
        if valid:
            break
        radii *= 0.999

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
