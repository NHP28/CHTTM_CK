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

    def get_initial_configs():
        configs = []
        
        # Config 1: Perturbed grid
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / (k + 0.5)
        centers1 = []
        for i in range(k):
            for j in range(k):
                if len(centers1) < n:
                    centers1.append([(i + 0.5) / k, (j + 0.5) / k])
        c1 = np.array(centers1)
        r1 = np.full(n, r_base * 0.8)
        configs.append((c1, r1))

        # Config 2: Hexagonal-like staggered rows
        centers2 = []
        rows = int(np.ceil(np.sqrt(n * 1.2)))
        idx = 0
        for i in range(rows):
            cols = int(np.ceil(np.sqrt(n)))
            y = (i + 0.5) / rows
            for j in range(cols):
                if idx < n:
                    x = (j + 0.5 + (0.5 if i % 2 == 1 else 0)) / (cols + 0.5)
                    if x < 1.0 and y < 1.0:
                        centers2.append([x, y])
                        idx += 1
        if len(centers2) < n:
            # fill remainder randomly
            while len(centers2) < n:
                centers2.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        c2 = np.array(centers2[:n])
        r2 = np.full(n, 0.05)
        configs.append((c2, r2))

        # Config 3: Bi-modal (some larger circles in corners/edges, smaller in middle)
        c3 = np.zeros((n, 2))
        r3 = np.zeros(n)
        # corners
        corner_pos = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for i in range(min(4, n)):
            c3[i] = corner_pos[i]
            r3[i] = 0.12
        # edges and center
        for i in range(4, n):
            c3[i] = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
            r3[i] = 0.06
        configs.append((c3, r3))

        return configs

    best_centers = None
    best_radii = None
    best_score = -1.0

    configs = get_initial_configs()

    # Add random restarts if time permits
    while time.perf_counter() - start_time < time_budget * 0.85:
        if len(configs) == 0:
            c_rand = np.random.uniform(0.15, 0.85, size=(n, 2))
            r_rand = np.full(n, 0.05)
            configs.append((c_rand, r_rand))
        
        init_c, init_r = configs.pop(0)

        # Optimization variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([init_c[:, 0], init_c[:, 1], init_r])

        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2 * n:])

        # Constraints
        # 1. r_i > 0 (handled by bounds)
        # 2. r_i <= x_i <= 1 - r_i
        # 3. r_i <= y_i <= 1 - r_i
        # 4. dist(c_i, c_j) >= r_i + r_j
        
        ineq_constraints = []

        # Containment constraints
        for i in range(n):
            # x_i - r_i >= 0
            ineq_constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2 * n + i]})
            # 1 - x_i - r_i >= 0
            ineq_constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2 * n + i]})
            # y_i - r_i >= 0
            ineq_constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2 * n + i]})
            # 1 - y_i - r_i >= 0
            ineq_constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2 * n + i]})

        # Non-overlap constraints
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            ineq_constraints.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: np.sqrt((x[i] - x[j])**2 + (x[n + i] - x[n + j])**2) - (x[2 * n + i] + x[2 * n + j])
            })

        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints=ineq_constraints,
                bounds=bounds,
                options={'maxiter': 250, 'ftol': 1e-6}
            )

            if res.success or res.fun < 0:
                score = -res.fun
                c_opt = np.column_stack((res.x[:n], res.x[n:2*n]))
                r_opt = res.x[2*n:]

                # Validate and slightly shrink to ensure tolerance 1e-9 feasibility
                valid = True
                for i in range(n):
                    if r_opt[i] <= 0 or c_opt[i, 0] - r_opt[i] < -1e-12 or c_opt[i, 0] + r_opt[i] > 1.0 + 1e-12:
                        valid = False
                    if c_opt[i, 1] - r_opt[i] < -1e-12 or c_opt[i, 1] + r_opt[i] > 1.0 + 1e-12:
                        valid = False
                for i, j in pairs:
                    dist = np.linalg.norm(c_opt[i] - c_opt[j])
                    if dist < r_opt[i] + r_opt[j] - 1e-12:
                        valid = False

                if valid:
                    # Safe shrink to strictly meet 1e-9 tolerance
                    r_opt *= 0.999995
                    # Re-verify containment & boundaries strictly
                    score_val = np.sum(r_opt)
                    if score_val > best_score:
                        best_score = score_val
                        best_centers = c_opt.copy()
                        best_radii = r_opt.copy()
        except Exception:
            pass

        if time.perf_counter() - start_time > time_budget * 0.85:
            break

    if best_centers is not None:
        return best_centers, best_radii

    # Fallback to simple grid if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(i + 0.5) / k, (j + 0.5) / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
