"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()

    # Generate multiple diverse initial layouts
    initial_layouts = []

    # Layout 1: Grid-based layout
    k = int(np.ceil(np.sqrt(n)))
    r0 = 0.4 / k
    grid_centers = np.array(
        [(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k]
        for i in range(k)
        for j in range(k)
    )[:n]
    grid_radii = np.full(n, r0)
    initial_layouts.append((grid_centers, grid_radii))

    # Layout 2: Hexagonal-ish staggered rows
    hex_centers = []
    y_step = np.sqrt(3) / 2 / (k - 1) if k > 1 else 0.5
    for i in range(k):
        x_step = 1.0 / (k + (i % 2))
        for j in range(k + (i % 2)):
            if len(hex_centers) < n:
                x = (j + 0.5) * x_step
                y = i * y_step
                if y > 1.0:
                    y = 1.0
                hex_centers.append([x, y])
    while len(hex_centers) < n:
        hex_centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
    hex_centers = np.array(hex_centers[:n])
    hex_centers = np.clip(hex_centers, 0.1, 0.9)
    hex_radii = np.full(n, 0.05)
    initial_layouts.append((hex_centers, hex_radii))

    # Layout 3: Random with varied radii potential
    np.random.seed(42)
    rand_centers = np.random.uniform(0.15, 0.85, size=(n, 2))
    rand_radii = np.full(n, 0.04)
    initial_layouts.append((rand_centers, rand_radii))

    best_packing = None
    best_score = -1.0

    def objective(x_vars):
        # maximize sum of radii -> minimize negative sum of radii
        return -np.sum(x_vars[2 * n :])

    def constraints_func(x_vars):
        c = x_vars[: 2 * n].reshape(n, 2)
        r = x_vars[2 * n :]
        
        # Containment constraints: r_i <= c_i[0] <= 1 - r_i and r_i <= c_i[1] <= 1 - r_i
        # i.e., c_i[0] - r_i >= 0, 1 - r_i - c_i[0] >= 0, etc.
        containment = []
        for i in range(n):
            containment.append(c[i, 0] - r[i])
            containment.append(1.0 - r[i] - c[i, 0])
            containment.append(c[i, 1] - r[i])
            containment.append(1.0 - r[i] - c[i, 1])
            containment.append(r[i] - 1e-4)  # r_i >= 0.0001

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        overlaps = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                overlaps.append(dist - (r[i] + r[j]))

        return np.concatenate([containment, overlaps])

    # Try optimizing each initial layout if time permits
    for idx, (centers_init, radii_init) in enumerate(initial_layouts):
        if time.perf_counter() - start_time > time_budget * 0.7:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init])

        # Bounds for variables: centers in [0, 1], radii in [0.01, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6},
            )

            if res.success or res.fun < 0:
                c_opt = res.x[: 2 * n].reshape(n, 2)
                r_opt = res.x[2 * n :]
                
                # Verify validity and score
                score = np.sum(r_opt)
                if score > best_score:
                    # Validate strictly
                    valid = True
                    for i in range(n):
                        ri = r_opt[i]
                        xi, yi = c_opt[i]
                        if ri <= 0 or xi - ri < -1e-9 or xi + ri > 1 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1 + 1e-9:
                            valid = False
                            break
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(c_opt[i] - c_opt[j]) < r_opt[i] + r_opt[j] - 1e-9:
                                valid = False
                                break
                        if not valid:
                            break

                    if valid and score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    # Fallback if no optimization succeeded
    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)

    # Final safe shrinkage to ensure strict validity under 1e-9 tolerance
    c_final, r_final = best_packing
    r_final = r_final * 0.99999
    
    # Ensure strict bounds
    for i in range(n):
        r_final[i] = max(1e-5, r_final[i])
        c_final[i, 0] = np.clip(c_final[i, 0], r_final[i], 1.0 - r_final[i])
        c_final[i, 1] = np.clip(c_final[i, 1], r_final[i], 1.0 - r_final[i])

    return c_final, r_final
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
