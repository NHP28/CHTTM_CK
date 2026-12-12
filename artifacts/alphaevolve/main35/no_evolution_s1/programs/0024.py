"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def make_valid(centers, radii, n):
    """Ensure all circles are strictly inside the unit square and non-overlapping."""
    # Clip centers to be valid for current radii
    radii = np.maximum(radii, 1e-6)
    for i in range(n):
        r = radii[i]
        centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
        centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)

    # Iteratively push apart overlaps and adjust boundaries
    for _ in range(50):
        changed = False
        for i in range(n):
            r_i = radii[i]
            x_i, y_i = centers[i]
            # Box constraints
            if x_i < r_i:
                centers[i, 0] = r_i
                changed = True
            elif x_i > 1.0 - r_i:
                centers[i, 0] = 1.0 - r_i
                changed = True
            if y_i < r_i:
                centers[i, 1] = r_i
                changed = True
            elif y_i > 1.0 - r_i:
                centers[i, 1] = 1.0 - r_i
                changed = True

            for j in range(i + 1, n):
                dx = centers[j, 0] - centers[i, 0]
                dy = centers[j, 1] - centers[i, 1]
                dist = np.hypot(dx, dy)
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    if dist < 1e-12:
                        angle = np.random.uniform(0, 2 * np.pi)
                        dx, dy = np.cos(angle), np.sin(angle)
                        dist = 1e-12
                    overlap = min_dist - dist
                    push = overlap * 0.5
                    nx, ny = dx / dist, dy / dist
                    centers[i, 0] -= nx * push
                    centers[i, 1] -= ny * push
                    centers[j, 0] += nx * push
                    centers[j, 1] += ny * push
                    changed = True

                    # Re-clip
                    r_a = radii[i]
                    centers[i, 0] = np.clip(centers[i, 0], r_a, 1.0 - r_a)
                    centers[i, 1] = np.clip(centers[i, 1], r_a, 1.0 - r_a)
                    r_b = radii[j]
                    centers[j, 0] = np.clip(centers[j, 0], r_b, 1.0 - r_b)
                    centers[j, 1] = np.clip(centers[j, 1], r_b, 1.0 - r_b)
        if not legend_changed := changed:
            pass
        if not changed:
            break

    # Final shrinking to guarantee absolute validity
    for _ in range(10):
        max_over = 0.0
        for i in range(n):
            r = radii[i]
            if centers[i, 0] < r - 1e-12 or centers[i, 0] > 1 - r + 1e-12 or \
               centers[i, 1] < r - 1e-12 or centers[i, 1] > 1 - r + 1e-12:
                max_over = max(max_over, r - min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1]))
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    max_over = max(max_over, min_dist - dist)
        if max_over <= 0:
            break
        radii *= 0.999

    return centers, radii


def generate_initial_layout(n):
    """Generate a diverse starting layout with mixed circle sizes."""
    centers = []
    radii = []

    # Large circles in corners
    corner_r = 0.15
    corners = [(corner_r, corner_r), (1 - corner_r, corner_r),
               (corner_r, 1 - corner_r), (1 - corner_r, 1 - corner_r)]
    for c in corners:
        centers.append(c)
        radii.append(corner_r)

    # Edge circles
    edge_r = 0.10
    edges = [(0.5, edge_r), (0.5, 1 - edge_r), (edge_r, 0.5), (1 - edge_r, 0.5)]
    for c in edges:
        centers.append(c)
        radii.append(edge_r)

    # Fill remaining with grid or random positions
    while len(centers) < n:
        r = np.random.uniform(0.04, 0.08)
        c = [np.random.uniform(r, 1 - r), np.random.uniform(r, 1 - r)]
        # Check distance to existing
        valid = True
        for existing, er in zip(centers, radii):
            if np.hypot(c[0] - existing[0], c[1] - existing[1]) < r + er + 0.01:
                valid = False
                break
        if valid or len(centers) > n - 3:
            centers.append(c)
            radii.append(r)

    centers = np.array(centers[:n], dtype=float)
    radii = np.array(radii[:n], dtype=float)
    return make_valid(centers, radii, n)


def optimize_layout(centers, radii, time_limit):
    n = len(radii)
    x0 = np.concatenate([centers.flatten(), radii])

    # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    # Objective: maximize sum of radii -> minimize negative sum
    def obj(x):
        return -np.sum(x[2 * n:])

    def obj_grad(x):
        grad = np.zeros_like(x)
        grad[2 * n:] = -1.0
        return grad

    # Constraints
    cons = []

    # 1. Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
    for i in range(n):
        # x_i - r_i >= 0
        cons.append({'type': 'ineq',
                     'fun': lambda x, i=i: x[i] - x[2 * n + i],
                     'jac': lambda x, i=i: np.array([1.0 if j == i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})
        # 1 - r_i - x_i >= 0
        cons.append({'type': 'ineq',
                     'fun': lambda x, i=i: 1.0 - x[2 * n + i] - x[i],
                     'jac': lambda x, i=i: np.array([-1.0 if j == i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})
        # y_i - r_i >= 0
        cons.append({'type': 'ineq',
                     'fun': lambda x, i=i: x[n + i] - x[2 * n + i],
                     'jac': lambda x, i=i: np.array([1.0 if j == n + i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})
        # 1 - r_i - y_i >= 0
        cons.append({'type': 'ineq',
                     'fun': lambda x, i=i: 1.0 - x[2 * n + i] - x[n + i],
                     'jac': lambda x, i=i: np.array([-1.0 if j == n + i else (-1.0 if j == 2 * n + i else 0.0) for j in range(3 * n)])})
        # r_i >= 1e-4
        cons.append({'type': 'ineq',
                     'fun': lambda x, i=i: x[2 * n + i] - 1e-4,
                     'jac': lambda x, i=i: np.array([1.0 if j == 2 * n + i else 0.0 for j in range(3 * n)])})

    # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
    for i in range(n):
        for j in range(i + 1, n):
            def dist_ineq(x, i=i, j=j):
                dx = x[j] - x[i]
                dy = x[n + j] - x[n + i]
                return np.hypot(dx, dy) - (x[2 * n + i] + x[2 * n + j])

            def dist_jac(x, i=i, j=j):
                g = np.zeros(3 * n)
                dx = x[j] - x[i]
                dy = x[n + j] - x[n + i]
                d = np.hypot(dx, dy)
                if d < 1e-12:
                    d = 1e-12
                nx, ny = dx / d, dy / d
                g[i] = nx
                g[j] = -nx
                g[n + i] = ny
                g[n + j] = -ny
                g[2 * n + i] = -1.0
                g[2 * n + j] = -1.0
                return g

            cons.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

    # Bounds for optimization variables
    bounds = [(0, 1)] * (2 * n) + [(1e-4, 0.5)] * n

    try:
        res = minimize(obj, x0, method='SLSQP', jac=obj_grad, constraints=cons,
                       bounds=bounds, options={'maxiter': 150, 'ftol': 1e-6})
        if res.success or res.fun < -1.0:
            opt_x = res.x
            opt_centers = np.column_stack([opt_x[:n], opt_x[n:2 * n]])
            opt_radii = opt_x[2 * n:]
            return make_valid(opt_centers, opt_radii, n)
    except Exception:
        pass

    return centers, radii


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_centers, best_radii = generate_initial_layout(n)
    best_score = np.sum(best_radii)

    # Multi-start loop within time budget
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85 and attempts < 10:
        attempts += 1
        centers, radii = generate_initial_layout(n)
        # Perturb slightly
        centers += np.random.normal(0, 0.01, centers.shape)
        radii *= np.random.uniform(0.9, 1.1, radii.shape)
        centers, radii = make_valid(centers, radii, n)

        time_left = time_budget - (time.perf_counter() - start_time)
        if time_left < 0.2:
            break

        opt_centers, opt_radii = optimize_layout(centers, radii, time_left)
        score = np.sum(opt_radii)
        if score > best_score:
            # Verify validity strictly
            valid = True
            for i in range(n):
                r = opt_radii[i]
                if opt_centers[i, 0] < r - 1e-9 or opt_centers[i, 0] > 1 - r + 1e-9 or \
                   opt_centers[i, 1] < r - 1e-9 or opt_centers[i, 1] > 1 - r + 1e-9:
                    valid = False
                    break
                for j in range(i + 1, n):
                    d = np.hypot(opt_centers[i, 0] - opt_centers[j, 0], opt_centers[i, 1] - opt_centers[j, 1])
                    if d < opt_radii[i] + opt_radii[j] - 1e-9:
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                best_centers, best_radii = opt_centers, opt_radii
                best_score = score

    return make_valid(best_centers, best_radii, n)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
