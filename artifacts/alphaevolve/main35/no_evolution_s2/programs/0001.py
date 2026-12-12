"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        tol = 1e-9
        if np.any(radii <= 0) or np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        if np.any(centers - radii < -tol) or np.any(centers + radii > 1 + tol):
            return False
        dist = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        min_dist = dist - (radii[:, None] + radii[None, :])
        if np.any(min_dist < -tol):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        tol = 1e-9
        for _ in range(50):
            dist = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
            np.fill_diagonal(dist, np.inf)
            radii_sum = radii[:, None] + radii[None, :]
            violation = radii_sum - dist
            max_viol = np.max(violation)
            if max_viol <= tol:
                break
            # Slightly shrink radii to resolve overlap
            radii *= 0.99
            centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        return centers, radii

    def generate_initial_layouts(n):
        layouts = []
        # Layout 1: Hexagonal-ish grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers1 = []
        radii1 = []
        for i in range(k):
            for j in range(k):
                if len(centers1) < n:
                    x = (2 * i + 1) * r + (0.5 * r if j % 2 == 1 else 0)
                    y = (2 * j + 1) * r
                    centers1.append([x, y])
                    # Introduce size variation: larger corners/center, smaller elsewhere
                    dist_center = np.linalg.norm(np.array([x, y]) - 0.5)
                    rad = max(0.03, r * (0.9 + 0.3 * (0.5 - dist_center)))
                    radii1.append(rad)
        centers1 = np.array(centers1[:n])
        radii1 = np.array(radii1[:n])
        centers1, radii1 = make_valid(centers1, radii1)
        layouts.append((centers1, radii1))

        # Layout 2: Concentric rings / spiral
        centers2 = []
        radii2 = []
        for i in range(n):
            if i == 0:
                centers2.append([0.5, 0.5])
                radii2.append(0.12)
            else:
                angle = i * 2.405  # Golden angle
                dist = 0.05 + 0.35 * (i / n) ** 0.6
                x = 0.5 + dist * np.cos(angle)
                y = 0.5 + dist * np.sin(angle)
                centers2.append([x, y])
                radii2.append(max(0.03, 0.08 * (1 - i / n)))
        centers2 = np.array(centers2)
        radii2 = np.array(radii2)
        centers2, radii2 = make_valid(centers2, radii2)
        layouts.append((centers2, radii2))

        # Layout 3: Random perturbation of grid
        k2 = int(np.ceil(np.sqrt(n)))
        r2 = 0.48 / k2
        centers3 = []
        radii3 = []
        for i in range(k2):
            for j in range(k2):
                if len(centers3) < n:
                    x = (i + 0.5) / k2 + np.random.uniform(-0.02, 0.02)
                    y = (j + 0.5) / k2 + np.random.uniform(-0.02, 0.02)
                    centers3.append([np.clip(x, 0.1, 0.9), np.clip(y, 0.1, 0.9)])
                    radii3.append(r2 * np.random.uniform(0.7, 1.3))
        centers3 = np.array(centers3[:n])
        radii3 = np.array(radii3[:n])
        centers3, radii3 = make_valid(centers3, radii3)
        layouts.append((centers3, radii3))

        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = generate_initial_layouts(n)

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init])

        # Bounds: centers in [r_i, 1-r_i], radii in [0.01, 0.5]
        bounds = []
        for i in range(n):
            bounds.append((0.01, 0.99)) # x
        for i in range(n):
            bounds.append((0.01, 0.99)) # y
        for i in range(n):
            bounds.append((0.01, 0.49)) # r

        # Constraints
        def constraint_containment_min(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            return (c - r[:, None]).flatten()

        def constraint_containment_max(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            return (1 - r[:, None] - c).flatten()

        def constraint_overlap(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        constraints = [
            {'type': 'ineq', 'fun': constraint_containment_min},
            {'type': 'ineq', 'fun': constraint_containment_max},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        try:
            time_left = time_budget - (time.perf_counter() - start_time)
            max_iter = max(20, int(time_left * 40))
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', bounds=bounds, constraints=constraints,
                options={'maxiter': max_iter, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                sol_c = res.x[:2*n].reshape(n, 2)
                sol_r = res.x[2*n:]
                sol_c, sol_r = make_valid(sol_c, sol_r)
                score = np.sum(sol_r)
                if score > best_score and is_valid(sol_c, sol_r):
                    best_score = score
                    best_centers = sol_c.copy()
                    best_radii = sol_r.copy()
        except Exception:
            pass

    if best_centers is None:
        # Fallback to standard grid if optimization failed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
