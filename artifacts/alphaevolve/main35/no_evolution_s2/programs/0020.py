"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        c = centers.copy()
        r = radii.copy()
        # Enforce bounds
        for i in range(n):
            r[i] = max(1e-5, r[i])
            r[i] = min(r[i], c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
        # Shrink to avoid overlaps
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    min_dist = r[i] + r[j]
                    if dist < min_dist:
                        if dist > 1e-12:
                            overlap = min_dist - dist
                            direction = (c[j] - c[i]) / dist
                            c[i] -= direction * (overlap * 0.5)
                            c[j] += direction * (overlap * 0.5)
                        r[i] *= 0.99
                        r[j] *= 0.99
                        changed = True
            # Re-enforce bounds
            for i in range(n):
                r[i] = max(1e-5, r[i])
                r[i] = min(r[i], c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
            if not changed:
                break
        return c, r

    def get_initial_layouts():
        layouts = []
        
        # Layout 1: Grid with variable sizes (larger in corners)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers1 = []
        radii1 = []
        for i in range(k):
            for j in range(k):
                if len(centers1) >= n:
                    continue
                x = (2 * i + 1) * r_base
                y = (2 * j + 1) * r_base
                # Make corner circles larger
                dist_corner = min(x, 1-x) + min(y, 1-y)
                rad = r_base * (1.2 if (i == 0 or i == k-1) and (j == 0 or j == k-1) else 0.9)
                centers1.append([x, y])
                radii1.append(rad)
        layouts.append((np.array(centers1[:n]), np.array(radii1[:n])))

        # Layout 2: Hexagonal-ish staggered rows
        centers2 = []
        radii2 = []
        rows = int(np.ceil(np.sqrt(n * 1.2)))
        cols = int(np.ceil(n / rows))
        for r_idx in range(rows):
            for c_idx in range(cols):
                if len(centers2) >= n:
                    continue
                y = (r_idx + 0.5) / rows
                x_offset = 0.25 / rows if (r_idx % 2 == 1) else 0.0
                x = (c_idx + 0.5 + x_offset) / cols
                x = max(0.05, min(0.95, x))
                y = max(0.05, min(0.95, y))
                centers2.append([x, y])
                radii2.append(0.4 / max(rows, cols))
        layouts.append((np.array(centers2[:n]), np.array(radii2[:n])))

        # Layout 3: Random valid starting layout with size variability
        rng = np.random.default_rng(42)
        centers3 = rng.uniform(0.15, 0.85, size=(n, 2))
        radii3 = rng.uniform(0.04, 0.09, size=(n,))
        layouts.append(make_valid(centers3, radii3))

        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts()

    # Time allocation per layout refinement
    remaining_time = time_budget - (time.perf_counter() - start_time)
    if remaining_time <= 0:
        remaining_time = 0.1

    time_per_run = max(0.05, remaining_time / (len(layouts) + 5))

    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget - 0.05:
            break

        # Flatten variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([init_c.flatten(), init_r])

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        # Constraints
        # 1. Square containment: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # Equivalent to: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        def constraint_containment(vars):
            c = vars[:2*n].reshape((n, 2))
            r = vars[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - c[i, 0] - r[i])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - c[i, 1] - r[i])
            return np.array(res)

        # 2. No overlap: dist(c_i, c_j) >= r_i + r_j
        def constraint_overlap(vars):
            c = vars[:2*n].reshape((n, 2))
            r = vars[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        constraints = [
            {'type': 'ineq', 'fun': constraint_containment},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(vars):
            r = vars[2*n:]
            return -np.sum(r)

        def obj_grad(vars):
            grad = np.zeros_like(vars)
            grad[2*n:] = -1.0
            return grad

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                cur_c = res.x[:2*n].reshape((n, 2))
                cur_r = res.x[2*n:]
                cur_c, cur_r = make_valid(cur_c, cur_r)
                score = np.sum(cur_r)
                if score > best_score:
                    best_score = score
                    best_centers = cur_c
                    best_radii = cur_r
        except Exception:
            pass

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return make_valid(best_centers, best_radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
