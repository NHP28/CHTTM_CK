"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_valid_packing(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Force bounds on radii and centers
        for _ in range(5):
            # Enforce boundary constraints
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1.0 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1.0 - centers[:, 1])
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            
            # Enforce pairwise distance constraints
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-9:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        excess = min_d - d
                        # scale back radii slightly and push apart
                        scale = 0.999 * d / min_d
                        radii[i] *= scale
                        radii[j] *= scale
        return centers, radii

    # Generate candidate initial layouts
    layouts = []
    
    # 1. Hexagonal-ish grid
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.4 / k
    c_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) < n:
                x = (2 * i + 1 + (j % 2) * 0.5) * (1.0 / (k + 0.5))
                y = (2 * j + 1) * (1.0 / (k + 0.5))
                c_list.append([x, y])
    layouts.append((np.array(c_list[:n]), np.full(n, r_init * 0.8)))

    # 2. Random layout with larger circles near corners/edges
    np.random.seed(42)
    for _ in range(5):
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.random.uniform(0.03, 0.08, n)
        layouts.append((c, r))

    # 3. Concentric rings / structured layout
    c = []
    c.append([0.5, 0.5])
    for i in range(n - 1):
        angle = 2 * np.pi * i / (n - 1)
        dist = 0.35 + 0.05 * np.sin(i)
        c.append([0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)])
    layouts.append((np.array(c), np.full(n, 0.04)))

    best_centers = None
    best_radii = None
    best_score = -1.0

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        init_centers, init_radii = get_valid_packing(init_centers, init_radii)
        
        # Optimization vector x: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([init_centers[:, 0], init_centers[:, 1], init_radii])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraints_fun(x):
            cx = x[:n]
            cy = x[n:2*n]
            r = x[2*n:]
            
            cons = []
            # Boundary constraints: r <= cx <= 1-r, r <= cy <= 1-r
            for i in range(n):
                cons.append(cx[i] - r[i])
                cons.append(1.0 - r[i] - cx[i])
                cons.append(cy[i] - r[i])
                cons.append(1.0 - r[i] - cy[i])
                cons.append(r[i] - 1e-5) # min radius
                
            # Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
            for i in range(n):
                for j in range(i + 1, n):
                    d2 = (cx[i] - cx[j])**2 + (cy[i] - cy[j])**2
                    min_d = r[i] + r[j]
                    cons.append(d2 - min_d**2)
                    
            return np.array(cons)

        # Bounds
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            time_left = time_budget - (time.perf_counter() - start_time)
            if time_left < 0.2:
                break
            res = minimize(
                objective, x0, method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_fun},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                sol = res.x
                c_opt = np.column_stack([sol[:n], sol[n:2*n]])
                r_opt = sol[2*n:]
                c_opt, r_opt = get_valid_packing(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            continue

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        centers = np.array([[(i + 0.5) * (1.0 / k), (j + 0.5) * (1.0 / k)] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_centers, best_radii = get_valid_packing(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
