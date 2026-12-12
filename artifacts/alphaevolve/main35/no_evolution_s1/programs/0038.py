"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_guesses(n):
        guesses = []
        
        # 1. Hexagonal-like / staggered rows
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        centers = []
        for i in range(rows):
            y = (i + 0.5) / rows
            offset = 0.5 / cols if i % 2 == 1 else 0.0
            for j in range(cols):
                if len(centers) >= n:
                    break
                x = (j + 0.5) / cols + offset
                x = min(max(x, 0.1), 0.9)
                centers.append([x, y])
            if len(centers) >= n:
                break
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(centers[:n])
        # Hierarchical radii: corner/edge larger, inner smaller or diverse
        radii = np.ones(n) * 0.08
        for i in range(n):
            dist_edge = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = min(dist_edge * 0.95, 0.15)
        radii = np.clip(radii, 0.02, 0.2)
        guesses.append((centers, radii))

        # 2. Concentric / spiral / random multi-scale
        np.random.seed(42)
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii = np.random.uniform(0.04, 0.12, size=n)
        for i in range(n):
            dist_edge = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = min(radii[i], dist_edge * 0.95)
        guesses.append((centers, radii))

        # 3. Corner weighted layout
        centers = np.random.uniform(0.1, 0.9, size=(n, 2))
        # Place some near corners
        if n >= 4:
            centers[0] = [0.1, 0.1]
            centers[1] = [0.9, 0.1]
            centers[2] = [0.1, 0.9]
            centers[3] = [0.9, 0.9]
        radii = np.ones(n) * 0.06
        for i in range(n):
            dist_edge = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = min(radii[i], dist_edge * 0.95)
        guesses.append((centers, radii))

        return guesses

    def optimize_layout(centers_init, radii_init, maxiter=150):
        x0 = np.hstack([centers_init.flatten(), radii_init])
        
        # Bounds: x, y in [r_i, 1-r_i], r in [0.005, 0.5]
        bounds = []
        for i in range(n):
            bounds.append((0.001, 0.999)) # x
        for i in range(n):
            bounds.append((0.001, 0.999)) # y
        for i in range(n):
            bounds.append((0.005, 0.4))   # r

        # Constraints
        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            c = x[:n]
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i] - r[i])          # x_i - r_i >= 0
                res.append(1 - r[i] - c[i])      # 1 - x_i - r_i >= 0
                res.append(x[n+i] - r[i])        # y_i - r_i >= 0
                res.append(1 - r[i] - x[n+i])    # 1 - y_i - r_i >= 0
            return np.array(res)

        def constraint_overlap(x):
            c = x[:n].reshape(n, 1)
            y = x[n:2*n].reshape(n, 1)
            coords = np.hstack([c, y])
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(coords[i] - coords[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, 
                           options={'maxiter': maxiter, 'ftol': 1e-6, 'disp': False})
            if res.success or res.fun < 0:
                x_opt = res.x
                c_opt = np.vstack([x_opt[:n], x_opt[n:2*n]]).T
                r_opt = x_opt[2*n:]
                return c_opt, r_opt, -res.fun
        except Exception:
            pass
        return None, None, -1.0

    def make_valid(centers, radii):
        # Shrink radii slightly and adjust centers to strictly satisfy all constraints
        r = radii.copy()
        c = centers.copy()
        for _ in range(5):
            for i in range(n):
                c[i, 0] = np.clip(c[i, 0], r[i], 1 - r[i])
                c[i, 1] = np.clip(c[i, 1], r[i], 1 - r[i])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    req = r[i] + r[j]
                    if d < req + 1e-9:
                        if d < 1e-8:
                            dir_vec = np.random.randn(2)
                            dir_vec /= np.linalg.norm(dir_vec)
                        else:
                            dir_vec = (c[j] - c[i]) / d
                        overflow = (req - d) + 1e-7
                        r[i] = max(0.005, r[i] - overflow / 2)
                        r[j] = max(0.005, r[j] - overflow / 2)
                        c[i] -= dir_vec * (overflow / 4)
                        c[j] += dir_vec * (overflow / 4)
        # Final strict clamping
        for i in range(n):
            r[i] = min(r[i], c[i, 0], 1 - c[i, 0], c[i, 1], 1 - c[i, 1])
        return c, r

    best_score = -1.0
    best_centers = None
    best_radii = None

    guesses = get_initial_guesses(n)
    for centers_init, radii_init in guesses:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        c_opt, r_opt, score = optimize_layout(centers_init, radii_init, maxiter=100)
        if c_opt is not None:
            c_val, r_val = make_valid(c_opt, r_opt)
            s_val = np.sum(r_val)
            if s_val > best_score:
                best_score = s_val
                best_centers = c_val
                best_radii = r_val

    # If optimization failed or time permits, try perturbed runs of the best found so far
    if best_centers is None:
        best_centers, best_radii = guesses[0]
        best_centers, best_radii = make_valid(best_centers, best_radii)
        best_score = np.sum(best_radii)

    while time.perf_counter() - start_time < time_budget * 0.85:
        # Perturb best and re-optimize
        noise_c = np.random.normal(0, 0.02, size=best_centers.shape)
        noise_r = np.random.normal(0, 0.005, size=best_radii.shape)
        c_init = np.clip(best_centers + noise_c, 0.05, 0.95)
        r_init = np.clip(best_radii + noise_r, 0.01, 0.3)
        
        c_opt, r_opt, score = optimize_layout(c_init, r_init, maxiter=80)
        if c_opt is not None:
            c_val, r_val = make_valid(c_opt, r_opt)
            s_val = np.sum(r_val)
            if s_val > best_score:
                best_score = s_val
                best_centers = c_val
                best_radii = r_val
        else:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
