"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_valid_packing(centers, radii):
        # Clip centers to be safely inside
        radii = np.clip(radii, 1e-5, 0.5)
        for _ in range(50):
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            # Adjust radii to satisfy overlap constraints
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        if d > 1e-12:
                            scale = d / sum_r
                            radii[i] *= scale * 0.999
                            radii[j] *= scale * 0.999
                        else:
                            radii[i] *= 0.9
                            radii[j] *= 0.9
                        changed = True
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            if not changed:
                break
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # Layout 1: Grid with varying sizes (larger corners/edges, smaller center)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        c_list = []
        r_list = []
        for i in range(k):
            for j in range(k):
                if len(c_list) >= n:
                    break
                x = (2 * i + 1) * r_base
                y = (2 * j + 1) * r_base
                c_list.append([x, y])
                dist_edge = min(x, 1-x, y, 1-y)
                r_list.append(r_base * (1.0 + 0.5 * (0.5 - dist_edge)))
        layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))

        # Layout 2: Hexagonal-ish packing
        c_list = []
        r_list = []
        y = r_base
        row = 0
        while len(c_list) < n:
            x = r_base * (1.5 if row % 2 == 1 else 1.0)
            while x < 1.0 - r_base / 2 and len(c_list) < n:
                c_list.append([x, y])
                r_list.append(r_base * 0.95)
                x += 2 * r_base
            y += np.sqrt(3) * r_base
            row += 1
            if y > 1.0 - r_base:
                break
        while len(c_list) < n:
            c_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            r_list.append(r_base * 0.5)
        layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))

        # Layout 3: Random valid-ish
        c_list = []
        r_list = []
        for _ in range(n):
            c_list.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            r_list.append(0.08)
        layouts.append((np.array(c_list), np.array(r_list)))

        return layouts

    best_centers, best_radii = get_valid_packing(
        np.random.uniform(0.2, 0.8, (n, 2)), np.full(n, 0.05)
    )
    best_score = np.sum(best_radii)

    layouts = generate_initial_layouts()
    for centers_init, radii_init in layouts:
        c, r = get_valid_packing(centers_init.copy(), radii_init.copy())
        score = np.sum(r)
        if score > best_score:
            best_score = score
            best_centers, best_radii = c, r

    # Optimization using SLSQP
    def objective(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 0])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 1])
            cons.append(radii[i] - 1e-5) # radius positive

        # Overlap constraints: dist >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                cons.append(d - (radii[i] + radii[j]))
                
        return np.array(cons)

    # Try optimization on current best
    x0 = np.concatenate([best_centers.flatten(), best_radii])
    
    # We allocate remaining time for optimization
    elapsed = time.perf_counter() - start_time
    opt_time_budget = max(0.5, time_budget - elapsed - 0.5)
    
    # Bounding box for variables
    bounds = []
    for i in range(n):
        bounds.append((0.0, 1.0)) # x
        bounds.append((0.0, 1.0)) # y
    for i in range(n):
        bounds.append((1e-5, 0.5)) # r

    try:
        res = scipy.optimize.minimize(
            objective,
            x0,
            method='SLSQP',
            constraints={'type': 'ineq', 'fun': constraints_func},
            bounds=bounds,
            options={'maxiter': 100, 'ftol': 1e-4}
        )
        if res.success or res.fun < -best_score:
            opt_centers = res.x[:2*n].reshape((n, 2))
            opt_radii = res.x[2*n:]
            opt_centers, opt_radii = get_valid_packing(opt_centers, opt_radii)
            if np.sum(opt_radii) > best_score:
                best_score = np.sum(opt_radii)
                best_centers, best_radii = opt_centers, opt_radii
    except Exception:
        pass

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
