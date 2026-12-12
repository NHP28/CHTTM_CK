"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_score = -1.0
    best_centers = None
    best_radii = None

    def get_valid_packing(centers, radii):
        # Enforce boundary constraints
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            if radii[i] < 1e-6:
                radii[i] = 1e-6

        # Enforce non-overlap by scaling down if necessary, or iterative push
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    r_sum = radii[i] + radii[j]
                    if d < r_sum - 1e-12:
                        if d < 1e-9:
                            centers[j] += np.random.uniform(-1e-4, 1e-4, 2)
                            d = np.linalg.norm(centers[i] - centers[j])
                        factor = d / r_sum
                        radii[i] *= factor * 0.999
                        radii[j] *= factor * 0.999
                        changed = True
            for i in range(n):
                radii[i] = max(1e-6, min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1]))
            if not changed:
                break
        return centers, radii

    # Generate initial candidates
    candidates = []

    # Candidate 1: Perturbed grid with heterogeneous sizes
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    c_list = []
    r_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) < n:
                x = (2 * i + 1) * (1.0 / (2 * k))
                y = (2 * j + 1) * (1.0 / (2 * k))
                # Make corners and center larger
                dist_center = np.hypot(x - 0.5, y - 0.5)
                rad = r_base * (1.2 if dist_center < 0.2 or x < 0.2 or x > 0.8 or y < 0.2 or y > 0.8 else 0.8)
                c_list.append([x, y])
                r_list.append(rad)
    candidates.append((np.array(c_list), np.array(r_list)))

    # Candidate 2: Hexagonal-like staggered rows
    c_list = []
    r_list = []
    y = 0.1
    row = 0
    while len(c_list) < n:
        x_offset = 0.05 if row % 2 == 0 else 0.15
        x = x_offset
        while x < 0.95 and len(c_list) < n:
            c_list.append([x, y])
            r_list.append(0.06 if (x < 0.2 or x > 0.8 or y < 0.2 or y > 0.8) else 0.04)
            x += 0.18
        y += 0.16
        row += 1
    if len(c_list) == n:
        candidates.append((np.array(c_list), np.array(r_list)))

    # Candidate 3: Random diverse sizes
    np.random.seed(42)
    for _ in range(5):
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.random.uniform(0.03, 0.09, n)
        candidates.append((c, r))

    # SLSQP Optimization
    for init_c, init_r in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        x0 = np.concatenate([init_c.flatten(), init_r])

        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            radii = x[2*n:]
            return -np.sum(radii)

        def jacobian(x):
            grad = np.zeros(3*n)
            grad[2*n:] = -1.0  # derivative wrt radii is -1
            return grad

        # Constraints
        cons = []
        # 1. Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]}) # x - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]}) # 1 - x - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]}) # y - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]}) # 1 - y - r >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-5}) # r >= 1e-5

        # 2. Non-overlap constraints: dist(i, j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def non_overlap(x, i=i, j=j):
                    xi, yi, ri = x[i], x[n + i], x[2*n + i]
                    xj, yj, rj = x[j], x[n + j], x[2*n + j]
                    dx = xi - xj
                    dy = yi - yj
                    return np.sqrt(dx*dx + dy*dy) - (ri + rj)
                cons.append({'type': 'ineq', 'fun': non_overlap})

        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = minimize(objective, x0, method='SLSQP', jac=jacobian, constraints=cons, bounds=bounds,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                opt_x = res.x
                centers_opt = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                radii_opt = opt_x[2*n:]
                centers_opt, radii_opt = get_valid_packing(centers_opt, radii_opt)
                score = np.sum(radii_opt)
                if score > best_score:
                    best_score = score
                    best_centers = centers_opt.copy()
                    best_radii = radii_opt.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final verification and safety tightening
    best_centers, best_radii = get_valid_packing(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
