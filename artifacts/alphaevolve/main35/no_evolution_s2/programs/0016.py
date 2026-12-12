"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def check_time(margin=0.1):
        return (time.perf_counter() - start_time) > (time_budget - margin)

    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if np.any(radii <= 0) or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        # Containment
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1.0 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1.0 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, None] + radii[None, :]
        if np.any(dist < min_dist - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Scale radii down if overlapping or out of bounds
        for _ in range(50):
            # Boundaries
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1.0 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1.0 - centers[:, 1])
            
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-14
            np.fill_diagonal(dist, np.inf)
            sum_r = radii[:, None] + radii[None, :]
            violation = sum_r - dist
            max_viol = np.max(violation)
            if max_viol <= 1e-11:
                break
            # Reduce radii slightly
            radii *= 0.99
        return centers, np.maximum(radii, 1e-4)

    def get_initial_layouts():
        layouts = []
        
        # 1. Grid layout with varied radii (large in corners/center, smaller elsewhere)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r_base * 0.9)
        # make corners larger
        for idx, (cx, cy) in enumerate(centers):
            if (cx < 0.3 or cx > 0.7) and (cy < 0.3 or cy > 0.7):
                radii[idx] = r_base * 1.3
        layouts.append(make_valid(centers, radii))

        # 2. Hexagonal / triangular lattice packing
        centers_hex = []
        rows = int(np.ceil(np.sqrt(n)))
        dy = np.sqrt(3) / 2 * (1.0 / rows)
        dx = 1.0 / rows
        idx = 0
        r_hex = 0.5 * dx * 0.95
        for r_idx in range(rows):
            y = r_idx * dy + r_hex
            if y > 1.0 - r_hex:
                break
            cols = rows if r_idx % 2 == 0 else rows - 1
            offset = 0 if r_idx % 2 == 0 else dx / 2
            for c_idx in range(cols):
                x = c_idx * dx + offset + r_hex
                if x <= 1.0 - r_hex and idx < n:
                    centers_hex.append([x, y])
                    idx += 1
        while len(centers_hex) < n:
            centers_hex.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers_hex = np.array(centers_hex[:n])
        radii_hex = np.full(n, r_hex * 0.9)
        layouts.append(make_valid(centers_hex, radii_hex))

        # 3. Random heterogeneous layout with larger circles near edges
        np.random.seed(42)
        centers_rand = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii_rand = np.random.uniform(0.03, 0.08, size=(n,))
        layouts.append(make_valid(centers_rand, radii_rand))

        return layouts

    def optimize_layout(centers, radii):
        x0 = np.concatenate([centers.flatten(), radii])
        
        def objective(x):
            return -np.sum(x[2*n:])

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        def create_containment_constraints():
            cons = []
            for i in range(n):
                # x - r >= 0
                cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i],
                             'jac': lambda x, i=i: np.array([1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
                # 1 - x - r >= 0
                cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i],
                             'jac': lambda x, i=i: np.array([-1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
                # y - r >= 0
                cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i],
                             'jac': lambda x, i=i: np.array([1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
                # 1 - y - r >= 0
                cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i],
                             'jac': lambda x, i=i: np.array([-1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
                # r > 0
                cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-5,
                             'jac': lambda x, i=i: np.array([1.0 if k == 2*n + i else 0.0 for k in range(3*n)])})
            return cons

        constraints.extend(create_containment_constraints())

        # Non-overlap constraints: dist(c_i, c_j) - r_i - r_j >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def overlap_fun(x, i=i, j=j):
                    xi, yi = x[i], x[n + i]
                    xj, yj = x[j], x[n + j]
                    ri, rj = x[2*n + i], x[2*n + j]
                    dx = xi - xj
                    dy = yi - yj
                    return np.sqrt(dx*dx + dy*dy) - ri - rj

                def overlap_jac(x, i=i, j=j):
                    xi, yi = x[i], x[n + i]
                    xj, yj = x[j], x[n + j]
                    ri, rj = x[2*n + i], x[2*n + j]
                    dx = xi - xj
                    dy = yi - yj
                    dist = np.sqrt(dx*dx + dy*dy) + 1e-14
                    
                    jac = np.zeros(3*n)
                    jac[i] = dx / dist
                    jac[j] = -dx / dist
                    jac[n + i] = dy / dist
                    jac[n + j] = -dy / dist
                    jac[2*n + i] = -1.0
                    jac[2*n + j] = -1.0
                    return jac

                constraints.append({'type': 'ineq', 'fun': overlap_fun, 'jac': overlap_jac})

        options = {'maxiter': 250, 'ftol': 1e-7, 'disp': False}
        res = scipy.optimize.minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=constraints, options=options)
        
        if res.success or res.fun < -0.1:
            opt_x = res.x
            opt_centers = np.column_stack([opt_x[:n], opt_x[n:2*n]])
            opt_radii = opt_x[2*n:]
            opt_centers, opt_radii = make_valid(opt_centers, opt_radii)
            if is_valid(opt_centers, opt_radii):
                return opt_centers, opt_radii
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = get_initial_layouts()
    for centers, radii in layouts:
        if check_time(0.2):
            break
        try:
            c_opt, r_opt = optimize_layout(centers, radii)
            score = np.sum(r_opt)
            if score > best_score and is_valid(c_opt, r_opt):
                best_score = score
                best_centers, best_radii = c_opt, r_opt
        except Exception:
            continue

    # Perturbation and retry loop until time runs out
    attempt = 0
    while not check_time(0.1):
        if best_centers is None:
            break
        # Perturb best layout slightly
        np.random.seed(attempt)
        noise_c = np.random.normal(0, 0.01, size=best_centers.shape)
        noise_r = np.random.normal(0, 0.002, size=best_radii.shape)
        p_centers, p_radii = make_valid(best_centers + noise_c, np.maximum(0.01, best_radii + noise_r))
        
        try:
            c_opt, r_opt = optimize_layout(p_centers, p_radii)
            score = np.sum(r_opt)
            if score > best_score and is_valid(c_opt, r_opt):
                best_score = score
                best_centers, best_radii = c_opt, r_opt
        except Exception:
            pass
        attempt += 1

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to initial grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
