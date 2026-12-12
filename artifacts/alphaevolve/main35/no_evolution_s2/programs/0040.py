"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-12:
                            direction = np.array([1.0, 0.0])
                        else:
                            direction = (centers[j] - centers[i]) / d
                        excess = (min_d - d) / 2.0
                        centers[i] -= direction * excess
                        centers[j] += direction * excess
                        changed = True
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not changed:
                break
        
        for i in range(n):
            max_r = min(centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            radii[i] = min(radii[i], max_r)
        
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if radii[i] + radii[j] > d:
                        scale = d / (radii[i] + radii[j])
                        radii[i] *= scale * 0.9999
                        radii[j] *= scale * 0.9999
                        changed = True
            if not changed:
                break
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # Layout 1: Diverse random + greedy + jitter
        np.random.seed(42)
        c = np.random.uniform(0.1, 0.9, (n, 2))
        r = np.random.uniform(0.03, 0.12, n)
        layouts.append((c, r))
        
        # Layout 2: Corner/edge heavy with some small in middle
        c = []
        r = []
        # 4 corners, 4 edges, rest inside
        corners = [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]]
        for pt in corners:
            c.append(pt)
            r.append(0.1)
        edges = [[0.5, 0.1], [0.1, 0.5], [0.9, 0.5], [0.5, 0.9]]
        for pt in edges:
            c.append(pt)
            r.append(0.08)
        while len(c) < n:
            c.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            r.append(0.05)
        layouts.append((np.array(c), np.array(r)))

        # Layout 3: Hex-like grid
        k = int(np.ceil(np.sqrt(n)))
        step = 1.0 / (k + 1)
        c_list = []
        for i in range(k):
            for j in range(k):
                c_list.append([(i + 1) * step, (j + 1) * step])
        c = np.array(c_list[:n])
        r = np.full(n, step * 0.45)
        layouts.append((c, r))

        return layouts

    best_score = -1.0
    best_packing = None

    layouts = generate_initial_layouts()
    
    # Also add some randomized restarts
    for seed in range(10):
        np.random.seed(seed * 13)
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.random.uniform(0.03, 0.1, n)
        layouts.append((c, r))

    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        init_c, init_r = make_valid(init_c.copy(), init_r.copy())
        
        x0 = np.hstack([init_c.flatten(), init_r])
        
        def objective(x):
            return -np.sum(x[2*n:])

        constraints = []
        
        # Containment constraints
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i*2] - x[2*n+i]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i*2] - x[2*n+i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i*2+1] - x[2*n+i]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i*2+1] - x[2*n+i]})
            # r_i >= 0.01
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - 0.01})

        # Non-overlap constraints
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            constraints.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: np.linalg.norm(x[2*i:2*i+2] - x[2*j:2*j+2]) - (x[2*n+i] + x[2*n+j])
            })

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        for i in range(n):
            bounds.append((0.0, 0.5))

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints, bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                sol_x = res.x
                c_sol = sol_x[:2*n].reshape(n, 2)
                r_sol = sol_x[2*n:]
                c_sol, r_sol = make_valid(c_sol, r_sol)
                score = np.sum(r_sol)
                if score > best_score:
                    best_score = score
                    best_packing = (c_sol.copy(), r_sol.copy())
        except Exception:
            pass

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
