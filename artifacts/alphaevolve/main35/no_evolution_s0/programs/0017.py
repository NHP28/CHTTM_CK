"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_time_left():
        return time_budget - (time.perf_counter() - start_time)

    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Bounds check
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlap check
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
        if np.any(dist < min_dist - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, np.newaxis], 1.0 - radii[:, np.newaxis])
        # Iteratively push apart overlaps and adjust bounds
        for _ in range(50):
            # Bounds
            radii = np.maximum(1e-4, radii)
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            
            # Overlaps
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
            overlap = min_dist - dist
            max_ov = np.max(overlap)
            if max_ov < 1e-10:
                break
            # Shrink radii slightly
            radii *= 0.99
            for i in range(n):
                for j in range(i + 1, n):
                    d = dist[i, j]
                    m_d = radii[i] + radii[j]
                    if d < m_d:
                        if d < 1e-8:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = diff[i, j] / d
                        push = (m_d - d) * 0.5
                        centers[i] += dir_vec * push
                        centers[j] -= dir_vec * push
        return centers, radii

    def generate_candidates():
        cands = []
        
        # 1. Perturbed grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    x = (i + 0.5) / k + np.random.uniform(-0.02, 0.02)
                    y = (j + 0.5) / k + np.random.uniform(-0.02, 0.02)
                    centers.append([x, y])
                    # Mix large and small
                    if (i + j) % 3 == 0:
                        radii.append(r_base * 1.3)
                    else:
                        radii.append(r_base * 0.9)
        cands.append((np.array(centers), np.array(radii)))

        # 2. Corner-heavy / edge-heavy layout
        centers = []
        radii = []
        # 4 corners larger
        corner_r = 0.12
        c_pos = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
        for cp in c_pos:
            centers.append(cp)
            radii.append(corner_r)
        
        # Fill rest randomly or in ring
        while len(centers) < n:
            angle = np.random.uniform(0, 2 * np.pi)
            dist_from_c = np.random.uniform(0.1, 0.4)
            x = 0.5 + dist_from_c * np.cos(angle)
            y = 0.5 + dist_from_c * np.sin(angle)
            rad = np.random.uniform(0.04, 0.08)
            centers.append([x, y])
            radii.append(rad)
        cands.append((np.array(centers), np.array(radii)))

        # 3. Hexagonal-like packing
        centers = []
        radii = []
        r = 0.08
        y = r
        row = 0
        while len(centers) < n:
            x = r if row % 2 == 0 else r * 2
            while x <= 1 - r and len(centers) < n:
                centers.append([x + np.random.uniform(-0.01, 0.01), y + np.random.uniform(-0.01, 0.01)])
                radii.append(r * np.random.uniform(0.8, 1.2))
                x += 2 * r
            y += r * np.sqrt(3)
            row += 1
            if y > 1 - r:
                r *= 0.9
                y = r
                row = 0
        cands.append((np.array(centers), np.array(radii)))

        return cands

    best_centers = None
    best_radii = None
    best_score = -1.0

    candidates = generate_candidates()
    
    # Also add fallback standard grid
    k = int(np.ceil(np.sqrt(n)))
    r_fb = 0.45 / k
    fb_c = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    fb_r = np.full(n, r_fb)
    candidates.append((fb_c, fb_r))

    for centers_init, radii_init in candidates:
        if get_time_left() < 0.2:
            break
            
        centers_init, radii_init = make_valid(centers_init, radii_init)
        
        # Flatten: [x0, y0, ..., xn-1, yn-1, r0, ..., rn-1]
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Optimization
        def objective(x):
            return -np.sum(x[2*n:])

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Bounds constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0
        def make_bound_ineq(idx, is_x, is_upper):
            if is_x:
                var_idx = idx
            else:
                var_idx = n + idx
            r_idx = 2 * n + idx
            if is_upper:
                # 1 - r_i - coord >= 0
                return lambda x: 1.0 - x[r_idx] - x[var_idx]
            else:
                # coord - r_i >= 0
                return lambda x: x[var_idx] - x[r_idx]

        def make_bound_grad(idx, is_x, is_upper):
            if is_x:
                var_idx = idx
            else:
                var_idx = n + idx
            r_idx = 2 * n + idx
            grad = np.zeros(3 * n)
            if is_upper:
                grad[r_idx] = -1.0
                grad[var_idx] = -1.0
            else:
                grad[r_idx] = -1.0
                grad[var_idx] = 1.0
            return grad

        for i in range(n):
            for is_x in [True, False]:
                for is_upper in [True, False]:
                    fun = make_bound_ineq(i, is_x, is_upper)
                    jac = make_bound_grad(i, is_x, is_upper)
                    constraints.append({'type': 'ineq', 'fun': fun, 'jac': lambda x, j=jac: j})

        # Distance constraints between all pairs
        pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]
        
        def make_dist_ineq(i, j):
            xi_idx, yi_idx = i, n + i
            xj_idx, yj_idx = j, n + j
            ri_idx, rj_idx = 2*n + i, 2*n + j
            def fun(x):
                dx = x[xi_idx] - x[xj_idx]
                dy = x[yi_idx] - x[yj_idx]
                dist = np.sqrt(dx*dx + dy*dy + 1e-16)
                return dist - (x[ri_idx] + x[rj_idx])
            return fun

        def make_dist_grad(i, j):
            xi_idx, yi_idx = i, n + i
            xj_idx, yj_idx = j, n + j
            ri_idx, rj_idx = 2*n + i, 2*n + j
            def jac(x):
                grad = np.zeros(3 * n)
                dx = x[xi_idx] - x[xj_idx]
                dy = x[yi_idx] - x[yj_idx]
                dist = np.sqrt(dx*dx + dy*dy + 1e-16)
                if dist > 1e-10:
                    ux = dx / dist
                    uy = dy / dist
                else:
                    ux, uy = 1.0, 0.0
                grad[xi_idx] = ux
                grad[xj_idx] = -ux
                grad[yi_idx] = uy
                grad[yj_idx] = -uy
                grad[ri_idx] = -1.0
                grad[rj_idx] = -1.0
                return grad
            return jac

        for i, j in pair_indices:
            constraints.append({
                'type': 'ineq',
                'fun': make_dist_ineq(i, j),
                'jac': make_dist_grad(i, j)
            })

        # Variable bounds for optimizer: radii > 0, coordinates in [0, 1]
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        time_left = get_time_left()
        maxiter = 40 if time_left > 2.0 else 15

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': maxiter, 'ftol': 1e-6}
            )
            if res.success or res.nit > 0:
                opt_x = res.x
                c_opt = np.column_stack([opt_x[:n], opt_x[n:2*n]])
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            pass

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to valid grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
