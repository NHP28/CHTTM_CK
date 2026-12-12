"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_valid_packing(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(30):
            changed = False
            for i in range(n):
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        if d > 1e-12:
                            factor = (radii[i] + radii[j]) / d
                            # push apart slightly
                            centers[i] += (centers[i] - centers[j]) * (factor - 1) * 0.5
                            centers[j] += (centers[j] - centers[i]) * (factor - 1) * 0.5
                        sum_r = radii[i] + radii[j]
                        if sum_r > 0:
                            ratio = d / sum_r
                            radii[i] *= ratio * 0.9999
                            radii[j] *= ratio * 0.9999
                            changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        return centers, radii

    def generate_initials():
        inits = []
        # 1. Hexagonal-ish grid with varying radii (larger near center or corners)
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        c = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        if len(c) < n:
            c = np.vstack([c, np.random.rand(n - len(c), 2) * 0.8 + 0.1])
        r = np.ones(n) * 0.05
        # Make corner/edge circles slightly larger or smaller
        for i in range(n):
            dist_center = np.linalg.norm(c[i] - np.array([0.5, 0.5]))
            r[i] = np.clip(0.05 + 0.05 * (0.5 - dist_center), 0.02, 0.15)
        inits.append((c, r))

        # 2. Concentric rings / spiral
        angles = np.linspace(0, 4 * np.pi, n, endpoint=False)
        radii_spiral = np.linspace(0.1, 0.4, n)
        c2 = np.column_stack([0.5 + radii_spiral * np.cos(angles), 0.5 + radii_spiral * np.sin(angles)])
        r2 = np.ones(n) * 0.06
        inits.append((c2, r2))

        # 3. Random valid-ish
        np.random.seed(42)
        c3 = np.random.uniform(0.15, 0.85, (n, 2))
        r3 = np.ones(n) * 0.05
        inits.append((c3, r3))

        return inits

    best_centers = None
    best_radii = None
    best_score = -1.0

    inits = generate_initials()
    
    # Also add some randomized variants
    for _ in range(5):
        c, r = inits[0]
        c = np.clip(c + np.random.normal(0, 0.02, c.shape), 0.1, 0.9)
        r = np.clip(r + np.random.normal(0, 0.01, r.shape), 0.02, 0.15)
        inits.append((c, r))

    for c_init, r_init in inits:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        c_init, r_init = get_valid_packing(c_init, r_init)
        x0 = np.concatenate([c_init.flatten(), r_init])

        # Optimization variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        def obj(x):
            return -np.sum(x[2*n:])

        constraints = []
        # Containment constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
            # r_i >= 0.01
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.01})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                constraints.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.sqrt((x[i] - x[j])**2 + (x[n+i] - x[n+j])**2) - (x[2*n+i] + x[2*n+j])
                })

        bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n

        try:
            res = minimize(obj, x0, method='SLSQP', constraints=constraints, bounds=bounds, 
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cur_c = np.column_stack([res.x[:n], res.x[n:2*n]])
                cur_r = res.x[2*n:]
                cur_c, cur_r = get_valid_packing(cur_c, cur_r)
                score = np.sum(cur_r)
                if score > best_score:
                    best_score = score
                    best_centers = cur_c.copy()
                    best_radii = cur_r.copy()
        except Exception:
            continue

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return get_valid_packing(best_centers, best_radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
