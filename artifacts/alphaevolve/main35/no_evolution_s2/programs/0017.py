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

    # Generate a few diverse initial guesses for n=26
    def get_initial_configs():
        configs = []
        
        # Config 1: Hexagonal-like / perturbed grid with varying sizes
        np.random.seed(42)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / (k + 0.5)
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) >= n:
                    break
                x = (2 * i + 1) * r_base + np.random.uniform(-0.02, 0.02)
                y = (2 * j + 1) * r_base + np.random.uniform(-0.02, 0.02)
                x = np.clip(x, r_base, 1 - r_base)
                y = np.clip(y, r_base, 1 - r_base)
                centers.append([x, y])
                radii.append(r_base * np.random.uniform(0.8, 1.2))
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        # ensure validity
        radii = np.clip(radii, 0.01, 0.2)
        configs.append(np.hstack([centers, radii[:, None]]))

        # Config 2: Corner-heavy and edge-distributed circles + center
        c_list = []
        r_list = []
        # Corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for pt in corners:
            c_list.append(pt)
            r_list.append(0.12)
        # Edges
        edges = [[0.5, 0.1], [0.1, 0.5], [0.9, 0.5], [0.5, 0.9],
                 [0.3, 0.12], [0.7, 0.12], [0.3, 0.88], [0.7, 0.88],
                 [0.12, 0.3], [0.12, 0.7], [0.88, 0.3], [0.88, 0.7]]
        for pt in edges:
            if len(c_list) < n:
                c_list.append(pt)
                r_list.append(0.09)
        # Fill rest randomly inside
        while len(c_list) < n:
            c_list.append([np.random.uniform(0.3, 0.7), np.random.uniform(0.3, 0.7)])
            r_list.append(0.07)
        configs.append(np.hstack([np.array(c_list), np.array(r_list)[:, None]]))

        # Config 3: Concentric rings / spiral distribution
        c_list = []
        r_list = []
        for i in range(n):
            angle = 2 * np.pi * i / (n * 0.618)
            dist = 0.1 + 0.38 * np.sqrt(i / (n - 1)) if n > 1 else 0.1
            x = 0.5 + dist * np.cos(angle)
            y = 0.5 + dist * np.sin(angle)
            r = np.random.uniform(0.05, 0.1)
            x = np.clip(x, r, 1 - r)
            y = np.clip(y, r, 1 - r)
            c_list.append([x, y])
            r_list.append(r)
        configs.append(np.hstack([np.array(c_list), np.array(r_list)[:, None]]))

        return configs

    initial_configs = get_initial_configs()
    best_score = -1.0
    best_centers = None
    best_radii = None

    # Fallback default packing
    k = int(np.ceil(np.sqrt(n)))
    r_def = 0.5 / k
    best_centers = np.array([[(2 * i + 1) * r_def, (2 * j + 1) * r_def] for i in range(k) for j in range(k)][:n])
    best_radii = np.full(n, r_def) * 0.9
    best_score = np.sum(best_radii)

    def pack_objective(vars_flat):
        # maximize sum of radii -> minimize negative sum of radii
        return -np.sum(vars_flat[2 * n:])

    def get_constraints(n):
        cons = []
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, idx=i: v[2 * idx] - v[2 * n + idx]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, idx=i: 1.0 - v[2 * idx] - v[2 * n + idx]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, idx=i: v[2 * idx + 1] - v[2 * n + idx]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda v, idx=i: 1.0 - v[2 * idx + 1] - v[2 * n + idx]})
            # r_i >= 0.01
            cons.append({'type': 'ineq', 'fun': lambda v, idx=i: v[2 * n + idx] - 0.01})

        # Non-overlap constraints between all pairs
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda v, i=i, j=j: np.hypot(v[2 * i] - v[2 * j], v[2 * i + 1] - v[2 * j + 1]) - (v[2 * n + i] + v[2 * n + j])
                })
        return cons

    constraints = get_constraints(n)

    # Bounds for variables: x, y in [0, 1], r in [0.01, 0.5]
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n

    # Try optimizing each configuration
    for cfg in initial_configs:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        x0 = cfg.flatten()
        try:
            res = minimize(
                pack_objective,
                x0,
                method='SLSQP',
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 120, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                cur_vars = res.x
                c = cur_vars[:2 * n].reshape(n, 2)
                rad = cur_vars[2 * n:]
                
                # Make strictly feasible by slight shrinking
                valid = True
                # Check boundaries and overlaps
                for i in range(n):
                    if c[i, 0] - rad[i] < -1e-9 or c[i, 0] + rad[i] > 1 + 1e-9 or \
                       c[i, 1] - rad[i] < -1e-9 or c[i, 1] + rad[i] > 1 + 1e-9:
                        valid = False
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.linalg.norm(c[i] - c[j])
                        if dist < rad[i] + rad[j] - 1e-9:
                            valid = False

                if valid:
                    # Scale down slightly to ensure absolute compliance with tolerance 1e-9
                    rad_adjusted = rad * 0.995
                    score = np.sum(rad_adjusted)
                    if score > best_score:
                        best_score = score
                        best_centers = c.copy()
                        best_radii = rad_adjusted.copy()
        except Exception:
            continue

    # Final verification and safety adjustment
    for i in range(n):
        best_radii[i] = min(
            best_radii[i],
            best_centers[i, 0],
            1.0 - best_centers[i, 0],
            best_centers[i, 1],
            1.0 - best_centers[i, 1]
        )
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(best_centers[i] - best_centers[j])
            rad_sum = best_radii[i] + best_radii[j]
            if dist < rad_sum:
                factor = dist / rad_sum * 0.999999
                best_radii[i] *= factor
                best_radii[i] = max(best_radii[i], 1e-5)
                best_radii[j] *= factor
                best_radii[j] = max(best_radii[j], 1e-5)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
