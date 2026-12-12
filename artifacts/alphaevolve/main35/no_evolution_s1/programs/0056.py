"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def get_initial_layouts():
        layouts = []
        # Layout 1: Grid-like with some random jitter
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 1)
        centers1 = []
        for i in range(k):
            for j in range(k):
                if len(centers1) < n:
                    centers1.append([(i + 1) / (k + 1), (j + 1) / (k + 1)])
        layouts.append((np.array(centers1), np.full(n, r * 0.9)))

        # Layout 2: Concentric circles / spiral
        centers2 = []
        angles = np.linspace(0, 2 * np.pi * 3, n, endpoint=False)
        radii_guess = np.linspace(0.1, 0.4, n)
        for i in range(n):
            rad_dist = 0.4 * (1.0 - (i / max(1, n - 1)))
            centers2.append([0.5 + rad_dist * np.cos(angles[i]), 0.5 + rad_dist * np.sin(angles[i])])
        layouts.append((np.clip(np.array(centers2), 0.1, 0.9), np.full(n, 0.04)))

        # Layout 3: Random valid-ish
        np.random.seed(42)
        centers3 = np.random.uniform(0.2, 0.8, size=(n, 2))
        layouts.append((centers3, np.full(n, 0.03)))

        return layouts

    def pack_cost(vars_flat):
        # maximize sum of radii -> minimize negative sum of radii
        radii = vars_flat[2*n:]
        return -np.sum(radii)

    def make_constraints():
        cons = []
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def dist_constraint(vars_flat, i=i, j=j):
                    xi, yi = vars_flat[2*i], vars_flat[2*i+1]
                    xj, yj = vars_flat[2*j], vars_flat[2*j+1]
                    ri, rj = vars_flat[2*n+i], vars_flat[2*n+j]
                    dx = xi - xj
                    dy = yi - yj
                    return np.sqrt(dx*dx + dy*dy) - (ri + rj)
                cons.append({'type': 'ineq', 'fun': dist_constraint})

        # Boundary constraints
        for i in range(n):
            def box_xmin(vars_flat, i=i):
                return vars_flat[2*i] - vars_flat[2*n+i]
            def box_xmax(vars_flat, i=i):
                return 1.0 - vars_flat[2*i] - vars_flat[2*n+i]
            def box_ymin(vars_flat, i=i):
                return vars_flat[2*i+1] - vars_flat[2*n+i]
            def box_ymax(vars_flat, i=i):
                return 1.0 - vars_flat[2*i+1] - vars_flat[2*n+i]
            cons.extend([
                {'type': 'ineq', 'fun': box_xmin},
                {'type': 'ineq', 'fun': box_xmax},
                {'type': 'ineq', 'fun': box_ymin},
                {'type': 'ineq', 'fun': box_ymax}
            ])
        return cons

    constraints = make_constraints()

    layouts = get_initial_layouts()
    # Add random restarts if time permits
    np.random.seed(1337)
    for _ in range(5):
        centers_rand = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii_rand = np.full(n, 0.02)
        layouts.append((centers_rand, radii_rand))

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Bounds: centers in [0, 1], radii in [0.001, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                pack_cost,
                x0,
                method='SLSQP',
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                score = np.sum(r_opt)
                if score > best_score:
                    # Validate strictly
                    valid = True
                    # Check radii positive
                    if np.any(r_opt <= 0):
                        valid = False
                    # Check bounds
                    for i in range(n):
                        xi, yi = c_opt[i]
                        ri = r_opt[i]
                        if xi - ri < -1e-9 or xi + ri > 1.0 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1.0 + 1e-9:
                            valid = False
                    # Check overlaps
                    for i in range(n):
                        for j in range(i + 1, n):
                            dist = np.linalg.norm(c_opt[i] - c_opt[j])
                            if dist < (r_opt[i] + r_opt[j]) - 1e-9:
                                valid = False
                    if valid and score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        # Final safety shrink to guarantee absolute validity
        c, r = best_packing
        for i in range(n):
            r[i] = min(r[i], c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                sum_r = r[i] + r[j]
                if dist < sum_r:
                    factor = dist / sum_r * 0.999999
                    r[i] *= factor
                    r[j] *= factor
        return c, r

    # Fallback if optimization failed completely
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / (k + 1)
    centers = np.array([[(i + 1) / (k + 1), (j + 1) / (k + 1)] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.9)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
