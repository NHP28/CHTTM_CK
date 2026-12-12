"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(c, r):
        c = np.clip(c, r[:, None], 1.0 - r[:, None])
        for _ in range(20):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    min_d = r[i] + r[j]
                    if d < min_d:
                        if d < 1e-12:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (c[j] - c[i]) / d
                        diff = min_d - d
                        c[i] -= dir_vec * (diff / 2)
                        c[j] += dir_vec * (diff / 2)
                        changed = True
                c[i] = np.clip(c[i], r[i], 1.0 - r[i])
            if not changed:
                break
        for i in range(n):
            r[i] = min(r[i], c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(c[i] - c[j])
                max_r = d / (1.0 + (r[j] / r[i] if r[i] > 0 else 1.0)) # approx
                # Actually exact reduction:
                sum_r = r[i] + r[j]
                if sum_r > d:
                    # scale down proportionally
                    factor = d / sum_r
                    r[i] *= factor
                    r[j] *= factor
        c = np.clip(c, r[:, None], 1.0 - r[:, None])
        return c, r

    def get_initial_layouts():
        layouts = []
        
        # Layout 1: Grid
        k = int(np.ceil(np.sqrt(n)))
        r0 = 0.5 / k
        c0 = np.array([[(2 * i + 1) * r0, (2 * j + 1) * r0] for i in range(k) for j in range(k)][:n])
        rad0 = np.full(n, r0 * 0.95)
        layouts.append((c0, rad0))
        
        # Layout 2: Hexagonal-ish / Random perturbations
        np.random.seed(42)
        c1 = np.random.uniform(0.2, 0.8, size=(n, 2))
        rad1 = np.full(n, 0.08)
        layouts.append(make_valid(c1, rad1))
        
        # Layout 3: Corner biased
        c2 = np.zeros((n, 2))
        # 4 corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for i in range(min(4, n)):
            c2[i] = corners[i]
        for i in range(4, n):
            c2[i] = [0.2 + 0.6 * (i % 5) / 4.0, 0.2 + 0.6 * (i // 5) / 5.0]
        rad2 = np.full(n, 0.07)
        layouts.append(make_valid(c2, rad2))
        
        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    def objective(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def jac_objective(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    def constraints_func(x):
        c = x[:2*n].reshape((n, 2))
        r = x[2*n:]
        
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        # Total constraints: 4*n + n*(n-1)//2
        cons = []
        for i in range(n):
            cons.append(c[i, 0] - r[i])
            cons.append(1.0 - c[i, 0] - r[i])
            cons.append(c[i, 1] - r[i])
            cons.append(1.0 - c[i, 1] - r[i])
            
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                cons.append(dist - (r[i] + r[j]))
                
        return np.array(cons)

    layouts = get_initial_layouts()
    
    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([c_init.flatten(), r_init])
        
        # Bounds: centers in [0, 1], radii in [1e-4, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=jac_objective,
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )
            
            if res.success or res.nit > 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    # If no optimization succeeded, fall back to valid layout 0
    if best_centers is None:
        best_centers, best_radii = layouts[0]
        best_score = np.sum(best_radii)

    # Try random restarts if time permits
    while time.perf_counter() - start_time < time_budget * 0.85:
        noise = np.random.normal(0, 0.05, size=(n, 2))
        c_rand = np.clip(best_centers + noise, 0.1, 0.9)
        r_rand = best_radii * 0.9
        c_rand, r_rand = make_valid(c_rand, r_rand)
        x0 = np.concatenate([c_rand.flatten(), r_rand])
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=jac_objective,
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-5}
            )
            if res.success or res.nit > 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            break

    # Final safety pass to guarantee validity strictly within tolerance 1e-9
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
