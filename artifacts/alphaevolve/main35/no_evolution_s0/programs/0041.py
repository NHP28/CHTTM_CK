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
        if np.any(radii <= 0) or np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        # containment
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # overlap
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, None] + radii[None, :]
        if np.any(dist < min_dist - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        # Clip centers and shrink radii to strictly satisfy constraints
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Iterative adjustment
        for _ in range(50):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, None] + radii[None, :]
            violation = min_dist - dist
            max_viol = np.max(violation)
            if max_viol <= 1e-11:
                break
            # shrink radii slightly
            radii *= 0.99
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Generate initial guesses
    guesses = []
    
    # Guess 1: Hexagonal-ish grid with varied radii
    k = int(np.ceil(np.sqrt(n)))
    rx = np.linspace(0.15, 0.35, k)
    gy = np.linspace(0.1, 0.9, k)
    c_list = []
    r_list = []
    idx = 0
    for i in range(k):
        for j in range(k):
            if idx >= n:
                break
            x = (i + 0.5) / k
            y = (j + 0.5) / k
            c_list.append([x, y])
            r_list.append(0.3 / k)
            idx += 1
    if len(c_list) < n:
        c_list.append([0.5, 0.5])
        r_list.append(0.2 / k)
    c_arr = np.array(c_list[:n], dtype=float)
    r_arr = np.array(r_list[:n], dtype=float)
    guesses.append((c_arr, r_arr))

    # Guess 2: Different radii mix (larger in corners/center)
    c_list2 = []
    r_list2 = []
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for i, a in enumerate(angles):
        rad_dist = 0.35 + 0.15 * np.sin(i)
        x = 0.5 + rad_dist * np.cos(a)
        y = 0.5 + rad_dist * np.sin(a)
        c_list2.append([np.clip(x, 0.1, 0.9), np.clip(y, 0.1, 0.9)])
        r_list2.append(0.12 + 0.05 * (i % 3))
    guesses.append((np.clip(c_list2, 0.15, 0.85), np.array(r_list2)))

    # Guess 3: Simple random valid starting point
    np.random.seed(42)
    c_rand = np.random.uniform(0.2, 0.8, size=(n, 2))
    r_rand = np.full(n, 0.1)
    guesses.append((c_rand, r_rand))

    best_centers = None
    best_radii = None
    best_score = -1.0

    for c_init, r_init in guesses:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        
        # Optimize via SLSQP
        # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def constraints_func(x):
            cx = x[:n]
            cy = x[n:2*n]
            rad = x[2*n:]
            
            cons = []
            # Containment
            for i in range(n):
                cons.append(cx[i] - rad[i])
                cons.append(1.0 - rad[i] - cx[i])
                cons.append(cy[i] - rad[i])
                cons.append(1.0 - rad[i] - cy[i])
                cons.append(rad[i] - 0.01) # min radius
                
            # Non-overlap
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = (cx[i] - cx[j])**2 + (cy[i] - cy[j])**2
                    min_r = rad[i] + rad[j]
                    cons.append(dist_sq - min_r**2)
            return np.array(cons)

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.01, 0.5)) # r

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            continue

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
