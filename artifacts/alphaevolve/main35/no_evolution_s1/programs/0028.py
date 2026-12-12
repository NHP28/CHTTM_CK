"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        # Enforce bounds
        for i in range(n):
            radii[i] = max(radii[i], 1e-6)
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
        # Iteratively push apart overlapping circles and adjust radii
        for _ in range(50):
            changed = False
            for i in range(n):
                r_i = radii[i]
                c_i = centers[i]
                # Boundary constraints
                r_i = min(r_i, c_i[0], 1 - c_i[0], c_i[1], 1 - c_i[1])
                radii[i] = max(1e-6, r_i)
                for j in range(i + 1, n):
                    diff = centers[j] - centers[i]
                    dist = np.hypot(diff[0], diff[1])
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        if dist < 1e-9:
                            dir_vec = np.array([1.0, 0.0])
                            dist = 1e-9
                        else:
                            dir_vec = diff / dist
                        overlap = min_dist - dist
                        # Move apart
                        centers[i] -= dir_vec * (overlap * 0.5)
                        centers[j] += dir_vec * (overlap * 0.5)
                        # Re-clamp boundaries
                        for idx in (i, j):
                            centers[idx, 0] = np.clip(centers[idx, 0], radii[idx], 1 - radii[idx])
                            centers[idx, 1] = np.clip(centers[idx, 1], radii[idx], 1 - radii[idx])
                        changed = True
            # Shrink radii slightly if needed
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            if not changed:
                break
        # Final safety shrink
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for j in range(n):
                if i != j:
                    d = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                    if radii[i] + radii[j] > d:
                        excess = (radii[i] + radii[j] - d) / 2.0
                        radii[i] = max(1e-6, radii[i] - excess)
                        radii[j] = max(1e-6, radii[j] - excess)
        return centers, radii

    def evaluate_packing(centers, radii):
        c, r = make_valid(centers.copy(), radii.copy())
        return np.sum(r), c, r

    # Generate diverse initial seeds
    candidates = []

    # 1. Grid layout
    k = int(np.ceil(np.sqrt(n)))
    r_val = 0.4 / k
    c_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    r_grid = np.full(n, r_val)
    candidates.append((c_grid, r_grid))

    # 2. Perturbed grids with varying radii sizes
    for scale in [0.35, 0.45, 0.5]:
        r_val2 = scale / k
        c_p = c_grid + np.random.uniform(-0.02, 0.02, c_grid.shape)
        c_p = np.clip(c_p, r_val2, 1 - r_val2)
        candidates.append((c_p, np.full(n, r_val2)))

    # 3. Hexagonal-ish layout
    hex_centers = []
    row = 0
    y = 0.1
    while len(hex_centers) < n:
        x_offset = 0.05 if row % 2 == 0 else 0.12
        x = x_offset
        while x < 0.95 and len(hex_centers) < n:
            hex_centers.append([x, y])
            x += 0.18
        y += 0.15
        row += 1
    if len(hex_centers) < n:
        while len(hex_centers) < n:
            hex_centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
    c_hex = np.array(hex_centers[:n])
    r_hex = np.full(n, 0.08)
    candidates.append((c_hex, r_hex))

    best_score = -1
    best_centers = None
    best_radii = None

    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
        
        # Optimize using SLSQP
        x0 = np.hstack([c_init.flatten(), r_init])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraints_func(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            cons = []
            # Boundaries: r <= x <= 1-r, r <= y <= 1-r
            for i in range(n):
                cons.append(c[i, 0] - r[i])
                cons.append(1 - r[i] - c[i, 0])
                cons.append(c[i, 1] - r[i])
                cons.append(1 - r[i] - c[i, 1])
                cons.append(r[i] - 1e-6) # r > 0
            # Non-overlap: dist(i, j) >= r_i + r_j
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.hypot(c[i, 0] - c[j, 0], c[i, 1] - c[j, 1])
                    cons.append(d - (r[i] + r[j]))
            return np.array(cons)

        # Set bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-5}
            )
            if res.success or res.nit > 0:
                c_res = res.x[:2*n].reshape((n, 2))
                r_res = res.x[2*n:]
                score, c_val, r_val = evaluate_packing(c_res, r_res)
                if score > best_score:
                    best_score = score
                    best_centers = c_val
                    best_radii = r_val
        except Exception:
            pass

    # Fallback if optimization didn't trigger or fail
    if best_centers is None:
        best_score, best_centers, best_radii = evaluate_packing(c_grid, r_grid)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
