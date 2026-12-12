"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    Maximizes sum of radii using SLSQP with diverse starting configurations.
    """
    start_time = time.perf_counter()

    def get_initial_layouts(n):
        layouts = []

        # 1. Perturbed grid
        k = int(np.ceil(np.sqrt(n)))
        r_init = 0.4 / k
        centers = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    x = (2 * i + 1) * (0.5 / k)
                    y = (2 * j + 1) * (0.5 / k)
                    centers.append([x, y])
        centers = np.array(centers[:n])
        radii = np.full(n, r_init)
        layouts.append((centers, radii))

        # 2. Hexagonal-ish layout
        centers = []
        rows = int(np.ceil(np.sqrt(n * 1.1)))
        idx = 0
        for r_idx in range(rows):
            cols = rows if r_idx % 2 == 0 else rows - 1
            y = (r_idx + 0.5) / rows
            for c_idx in range(cols):
                if idx >= n:
                    break
                x = (c_idx + (0.5 if r_idx % 2 != 0 else 0.0) + 0.5) / rows
                x = np.clip(x, 0.1, 0.9)
                centers.append([x, y])
                idx += 1
        if len(centers) < n:
            while len(centers) < n:
                centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(centers[:n])
        radii = np.full(n, 0.3 / rows)
        layouts.append((centers, radii))

        # 3. Size-heterogeneous layout (some large, some small)
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.linspace(0.03, 0.08, n)
        # Place some large ones in corners
        if n >= 4:
            centers[0] = [0.15, 0.15]
            centers[1] = [0.85, 0.15]
            centers[2] = [0.15, 0.85]
            centers[3] = [0.85, 0.85]
            radii[0:4] = 0.12
        layouts.append((centers, radii))

        return layouts

    def objective(vars_flat):
        # We maximize sum of radii, so minimize negative sum
        radii = vars_flat[2 * n:]
        return -np.sum(radii)

    def constraint_bounds(vars_flat):
        # All variables must be within valid box, but bounds in minimize handle that.
        # Here we return distance constraints and containment constraints.
        centers = vars_flat[:2 * n].reshape((n, 2))
        radii = vars_flat[2 * n:]

        # Containment constraints: r <= x <= 1-r, r <= y <= 1-r
        # i.e., x - r >= 0, 1 - x - r >= 0, y - r >= 0, 1 - y - r >= 0
        containment = []
        for i in range(n):
            x, y = centers[i]
            r = radii[i]
            containment.extend([x - r, 1.0 - x - r, y - r, 1.0 - y - r])

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # i.e., dist^2 - (r_i + r_j)^2 >= 0
        overlap = []
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist_sq = dx * dx + dy * dy
                min_dist = radii[i] + radii[j]
                overlap.append(dist_sq - min_dist * min_dist)

        return np.array(containment + overlap)

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts(n)
    
    # Add some random perturbations of the best ideas if time permits
    while len(layouts) < 8:
        base_c, base_r = layouts[0]
        noise_c = np.random.normal(0, 0.02, size=base_c.shape)
        noise_r = np.random.normal(0, 0.005, size=base_r.shape)
        c = np.clip(base_c + noise_c, 0.05, 0.95)
        r = np.clip(base_r + noise_r, 0.01, 0.2)
        layouts.append((c, r))

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        # Ensure initial is valid-ish
        radii_init = np.clip(radii_init, 0.01, 0.25)
        x0 = np.concatenate([centers_init.flatten(), radii_init])

        # Bounds for variables: x, y in [0, 1], r in [0.001, 0.5]
        bounds = []
        for i in range(n):
            bounds.extend([(0.0, 1.0), (0.0, 1.0)])
        for i in range(n):
            bounds.append((0.001, 0.4))

        # Constraints dict
        cons = {'type': 'ineq', 'fun': constraint_bounds}

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 150, 'ftol': 1e-6}
            )

            if res.success or res.fun < 0:
                c_opt = res.x[:2 * n].reshape((n, 2))
                r_opt = res.x[2 * n:]
                
                # Verify validity and strict feasibility
                valid = True
                for i in range(n):
                    x, y = c_opt[i]
                    r = r_opt[i]
                    if r <= 0 or x - r < -1e-7 or x + r > 1.0 + 1e-7 or y - r < -1e-7 or y + r > 1.0 + 1e-7:
                        valid = False
                        break
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.linalg.norm(c_opt[i] - c_opt[j])
                        if dist < (r_opt[i] + r_opt[j]) - 1e-7:
                            valid = False
                            break

                if valid:
                    # Slightly shrink to guarantee strict validity
                    r_opt *= 0.995
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * (0.5 / k), (2 * j + 1) * (0.5 / k)] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
