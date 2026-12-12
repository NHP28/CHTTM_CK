"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_initial_layouts(n):
        layouts = []
        
        # 1. Grid layout
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.8)
        layouts.append(np.hstack([centers, radii[:, None]]))

        # 2. Corner/edge biased + center layout with varying radii
        np.random.seed(42)
        for _ in range(5):
            centers = np.random.uniform(0.15, 0.85, size=(n, 2))
            # Make some larger in corners
            for i in range(min(4, n)):
                cx = 0.1 if i % 2 == 0 else 0.9
                cy = 0.1 if i < 2 else 0.9
                centers[i] = [cx, cy]
            radii = np.random.uniform(0.03, 0.1, size=n)
            layouts.append(np.hstack([centers, radii[:, None]]))

        return layouts

    def pack_cost(x):
        # x contains [cx_0, cy_0, r_0, cx_1, cy_1, r_1, ...]
        radii = x[2::3]
        return -np.sum(radii)

    def optimize_layout(x0, time_limit):
        # Bounds for cx, cy in [r, 1-r], r in [0.01, 0.5]
        bounds = []
        for i in range(n):
            bounds.extend([(0.01, 0.99), (0.01, 0.99), (0.005, 0.45)])

        # Constraints
        # 1. Boundary: r <= x <= 1-r, r <= y <= 1-r => x - r >= 0, 1 - r - x >= 0, etc.
        cons = []
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[3*i] - x[3*i+2]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[3*i] - x[3*i+2]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[3*i+1] - x[3*i+2]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[3*i+1] - x[3*i+2]})

        # 2. Pairwise distance: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.sqrt((x[3*i] - x[3*j])**2 + (x[3*i+1] - x[3*j+1])**2) - (x[3*i+2] + x[3*j+2])
                })

        # Run SLSQP with maxiter adjustment based on time
        try:
            res = minimize(pack_cost, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                return res.x
        except Exception:
            pass
        return x0

    best_score = -1.0
    best_centers = None
    best_radii = None

    layouts = get_initial_layouts(n)
    for idx, layout in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
        
        x0 = layout.flatten()
        time_left = time_budget - (time.perf_counter() - start_time)
        optimized = optimize_layout(x0, time_left)

        centers = optimized[0::3].reshape(n, 1)
        centers = np.hstack([centers, optimized[1::3].reshape(n, 1)])
        radii = optimized[2::3]

        # Post-process to ensure strict validity (shrink radii slightly if needed)
        valid = True
        for i in range(n):
            if radii[i] <= 0 or centers[i, 0] - radii[i] < -1e-9 or centers[i, 0] + radii[i] > 1.000000001 or \
               centers[i, 1] - radii[i] < -1e-9 or centers[i, 1] + radii[i] > 1.000000001:
                valid = False
                break
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if d < radii[i] + radii[j] - 1e-9:
                    # shrink slightly
                    over = (radii[i] + radii[j] - d) / 2.0 + 1e-8
                    radii[i] = max(0.001, radii[i] - over)
                    radii[j] = max(0.001, radii[j] - over)

        # Re-check and bound strictly
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])

        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_radii = radii.copy()

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
