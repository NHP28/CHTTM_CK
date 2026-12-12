"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        # Bounds check
        if np.any(radii <= 0):
            return False
        if np.any(centers - radii < -1e-9) or np.any(centers + radii > 1 + 1e-9):
            return False
        # Overlap check
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii iteratively if needed to satisfy overlap and bounds
        for _ in range(10):
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            r_sum = radii[:, None] + radii[None, :]
            violation = r_sum - dist
            np.fill_diagonal(violation, 0)
            max_viol = np.max(violation)
            if max_viol <= 1e-12:
                break
            # Reduce radii of overlapping pairs
            radii *= 0.99
        # Final boundary clip
        radii = np.maximum(radii, 1e-5)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    def get_initial_layouts(n):
        layouts = []
        
        # 1. Square grid with varying radii
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r_base * 0.9)
        layouts.append((centers, radii))

        # 2. Hexagonal-like staggered rows
        centers_hex = []
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        dy = 1.0 / (rows + 1)
        dx = 1.0 / (cols + 1)
        idx = 0
        for i in range(rows):
            y = (i + 1) * dy
            shift = (dx / 2) if (i % 2 == 1) else 0
            for j in range(cols):
                if idx >= n:
                    break
                x = (j + 1) * dx + shift
                centers_hex.append([x, y])
                idx += 1
        centers_hex = np.array(centers_hex[:n])
        r_hex = min(dx, dy) * 0.4
        radii_hex = np.full(n, r_hex)
        layouts.append((centers_hex, radii_hex))

        # 3. Concentric/Ring or random-perturb mixed sizes
        np.random.seed(42)
        for _ in range(5):
            c = np.random.uniform(0.2, 0.8, size=(n, 2))
            r = np.random.uniform(0.03, 0.12, size=n)
            # Ensure they fit inside
            c = np.clip(c, r[:, None], 1.0 - r[:, None])
            layouts.append((c, r))

        return layouts

    best_score = -1.0
    best_packing = None

    layouts = get_initial_layouts(n)
    
    # We will use SLSQP to optimize
    for centers_init, radii_init0 in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init0])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            # r <= x <= 1 - r -> x - r >= 0 and 1 - r - x >= 0
            lower = c - r[:, None]
            upper = 1.0 - c - r[:, None]
            return np.concatenate([lower.flatten(), upper.flatten(), r])

        def constraint_overlap(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            diff = c[:, None, :] - c[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-16)
            r_sum = r[:, None] + r[None, :]
            # dist >= r_sum -> dist - r_sum >= 0 for i < j
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    res.append(dist[i, j] - (r[i] + r[j]))
            return np.array(res)

        # Build constraints for SLSQP
        # We use bounds for x and r directly where possible, but SLSQP handles constraints well.
        cons = [
            {'type': 'ineq', 'fun': lambda x: x[2*n:]}, # radii > 0
            {'type': 'ineq', 'fun': lambda x: x[:2*n].reshape(n, 2) - x[2*n:, None]}, # c - r >= 0
            {'type': 'ineq', 'fun': lambda x: 1.0 - x[:2*n].reshape(n, 2) - x[2*n:, None]}, # 1 - c - r >= 0
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        # Feasible starting point adjustment
        centers_init, radii_init = make_valid(centers_init, radii_init0)
        x0 = np.concatenate([centers_init.flatten(), radii_init])

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons, 
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.status in [3, 4]: # 3/4 are iteration limits, often still valid/improved
                c_opt = res.x[:2*n].reshape(n, 2)
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

    # Fallback if no layout succeeded
    if best_packing is None or not is_valid(best_packing[0], best_packing[1]):
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
