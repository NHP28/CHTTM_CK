"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if np.any(radii <= 0) or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        # Bounds check
        if np.any(centers - radii < -1e-9) or np.any(centers + radii > 1.0 + 1e-9):
            return False
        # Overlap check
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, None] + radii[None, :]
        if np.any(dist < min_dist - 1e-9):
            return False
        return True

    def repair_and_shrink(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii if overlaps occur
        for _ in range(10):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if d < req:
                        factor = d / req * 0.999
                        radii[i] *= factor
                        radii[j] *= factor
                        changed = True
            # Also boundary
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1.0 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1.0 - centers[:, 1])
            if not changed:
                break
        return centers, np.maximum(radii, 1e-5)

    def generate_initial_layouts():
        layouts = []
        
        # 1. Grid layout
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r * 0.9)
        layouts.append((c, rad))
        
        # 2. Hexagonal-ish layout
        c_hex = []
        rows = int(np.ceil(np.sqrt(n * 2 / np.sqrt(3))))
        y_step = np.sqrt(3) / 2 / max(1, rows - 1)
        idx = 0
        for r_i in range(rows):
            y = r_i * y_step if rows > 1 else 0.5
            cols = int(np.ceil(np.sqrt(n)))
            x_step = 1.0 / max(1, cols)
            offset = (r_i % 2) * (x_step / 2)
            for c_j in range(cols):
                if idx >= n:
                    break
                x = c_j * x_step + offset + x_step/2
                if 0 <= x <= 1 and 0 <= y <= 1:
                    c_hex.append([x, y])
                    idx += 1
        if len(c_hex) < n:
            while len(c_hex) < n:
                c_hex.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        c_hex = np.array(c_hex[:n])
        rad_hex = np.full(n, 0.05)
        layouts.append(repair_and_shrink(c_hex, rad_hex))
        
        # 3. Corner/edge biased + center layout
        c_rand = np.random.uniform(0.1, 0.9, size=(n, 2))
        rad_rand = np.full(n, 0.04)
        layouts.append(repair_and_shrink(c_rand, rad_rand))
        
        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = generate_initial_layouts()
    
    # Fallback default
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    fallback_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r * 0.99)
    best_centers, best_radii = fallback_centers, fallback_radii
    best_score = np.sum(best_radii)

    # Optimization setup
    # variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    
    def objective(x):
        return -np.sum(x[2*n:])

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 0])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 1])
            cons.append(radii[i]) # radius > 0
            
        # Distance constraints: dist(i, j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                cons.append(d - (radii[i] + radii[j]))
                
        return np.array(cons)

    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([init_c.flatten(), init_r])
        
        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-6, 0.5)) # r

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.status in [0, 4]: # 4 is iteration limit reached, often still valid
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape((n, 2))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = repair_and_shrink(c_opt, r_opt)
                
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            continue

    # Try random restarts if time permits
    while time.perf_counter() - start_time < time_budget * 0.85:
        noise = np.random.normal(0, 0.05, size=(n, 2))
        c_rand = np.clip(best_centers + noise, 0.1, 0.9)
        r_rand = best_radii * np.random.uniform(0.9, 1.0, size=n)
        c_rand, r_rand = repair_and_shrink(c_rand, r_rand)
        
        x0 = np.concatenate([c_rand.flatten(), r_rand])
        bounds = [(0.0, 1.0)]*n + [(0.0, 1.0)]*n + [(1e-6, 0.5)]*n
        
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-5}
            )
            if res.success or res.status in [0, 4]:
                opt_x = res.x
                c_opt = opt_x[:2*n].reshape((n, 2))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = repair_and_shrink(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            break

    # Final guarantee of validity
    best_centers, best_radii = repair_and_shrink(best_centers, best_radii)
    if not is_valid(best_centers, best_radii):
        return fallback_centers, fallback_radii
        
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
