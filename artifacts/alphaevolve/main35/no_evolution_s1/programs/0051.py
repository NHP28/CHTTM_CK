"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_time_left():
        return time_budget - (time.perf_counter() - start_time)

    def is_valid(centers, radii):
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Containment check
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

    def enforce_validity(centers, radii):
        # Clip centers and shrink radii slightly to guarantee validity
        radii = np.maximum(radii, 1e-5)
        for _ in range(5):
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-16)
            np.fill_diagonal(dist, np.inf)
            min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
            violation = min_dist - dist
            np.fill_diagonal(violation, 0)
            max_viol = np.max(violation, axis=1)
            for i in range(n):
                if max_viol[i] > 0:
                    radii[i] = max(1e-5, radii[i] - 0.5 * max_viol[i] - 1e-6)
            # Also adjust pairs violating distance
            for i in range(n):
                for j in range(i + 1, n):
                    d = dist[i, j]
                    req = radii[i] + radii[j]
                    if d < req:
                        excess = req - d
                        # Push apart
                        if d > 1e-8:
                            dir_vec = (centers[j] - centers[i]) / d
                        else:
                            dir_vec = np.array([1.0, 0.0])
                        centers[i] -= 0.5 * excess * dir_vec
                        centers[j] += 0.5 * excess * dir_vec
        centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
        centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
        return centers, radii

    def generate_candidate_layouts(n):
        layouts = []
        
        # Layout 1: Mixed radii (some large in corners/edges, rest smaller)
        # 4 large in corners, 4 medium on edges, rest grid
        c = []
        r = []
        # Corners
        rc = 0.15
        c.append([rc, rc]); r.append(rc)
        c.append([1-rc, rc]); r.append(rc)
        c.append([rc, 1-rc]); r.append(rc)
        c.append([1-rc, 1-rc]); r.append(rc)
        
        # Edges
        re = 0.10
        c.append([0.5, re]); r.append(re)
        c.append([0.5, 1-re]); r.append(re)
        c.append([re, 0.5]); r.append(re)
        c.append([1-re, 0.5]); r.append(re)
        
        # Fill rest with smaller grid
        rem = n - len(c)
        if rem > 0:
            k = int(np.ceil(np.sqrt(rem)))
            rs = 0.08
            xs = np.linspace(0.25, 0.75, k)
            ys = np.linspace(0.25, 0.75, k)
            count = 0
            for xi in xs:
                for yj in ys:
                    if count < rem:
                        c.append([xi, yj])
                        r.append(rs)
                        count += 1
        layouts.append((np.array(c[:n]), np.array(r[:n])))

        # Layout 2: Hexagonal-ish layout
        c = []
        r = []
        rows = 5
        cols = 6
        count = 0
        for i in range(rows):
            for j in range(cols):
                if count >= n:
                    break
                y = (i + 0.5) / rows
                x = (j + (0.5 if i % 2 == 1 else 0.0)) / cols
                x = np.clip(x, 0.08, 0.92)
                y = np.clip(y, 0.08, 0.92)
                c.append([x, y])
                r.append(0.07)
                count += 1
        if len(c) < n:
            for _ in range(n - len(c)):
                c.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
                r.append(0.06)
        layouts.append((np.array(c[:n]), np.array(r[:n])))

        # Layout 3: Random perturbed with varied radii
        np.random.seed(42)
        c = np.random.uniform(0.15, 0.85, (n, 2))
        r = np.random.uniform(0.05, 0.12, n)
        layouts.append((c, r))

        # Layout 4: Concentric / spiral-ish
        c = []
        r = []
        for i in range(n):
            angle = i * 2.4
            rad = 0.1 + 0.35 * (i / max(1, n - 1))
            x = 0.5 + rad * np.cos(angle)
            y = 0.5 + rad * np.sin(angle)
            c.append([x, y])
            r.append(0.07)
        layouts.append((np.array(c), np.array(r)))

        return layouts

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Fallback initial valid packing
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.4 / k
    fallback_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r_init)
    best_centers, best_radii = enforce_validity(fallback_centers, fallback_radii)
    best_score = np.sum(best_radii)

    layouts = generate_candidate_layouts(n)
    
    # Add perturbed versions of layouts
    all_starts = []
    for c, r in layouts:
        all_starts.append((c, r))
        for _ in range(3):
            c_pert = c + np.random.normal(0, 0.02, c.shape)
            r_pert = r * np.random.uniform(0.9, 1.1, r.shape)
            all_starts.append((c_pert, r_pert))

    for c_init, r_init in all_starts:
        if get_time_left() < 0.2:
            break
            
        c_init, r_init = enforce_validity(c_init, r_init)
        
        # Optimization via SLSQP
        # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])

        def objective(x):
            # Maximize sum of radii -> minimize negative sum
            return -np.sum(x[2*n:])

        def obj_jac(x):
            grad = np.zeros(3*n)
            grad[2*n:] = -1.0
            return grad

        constraints = []

        # 1. Containment constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # x_i - r_i >= 0 => x_i - r_i >= 0
        # 1 - x_i - r_i >= 0
        # y_i - r_i >= 0
        # 1 - y_i - r_i >= 0
        for i in range(n):
            def make_cont_ineq(idx, mode):
                if mode == 'xmin':
                    return lambda x: x[idx] - x[2*n + idx]
                elif mode == 'xmax':
                    return lambda x: 1.0 - x[idx] - x[2*n + idx]
                elif mode == 'ymin':
                    return lambda x: x[n + idx] - x[2*n + idx]
                else:
                    return lambda x: 1.0 - x[n + idx] - x[2*n + idx]
            
            def make_cont_jac(idx, mode, dim):
                g = np.zeros(3*n)
                if mode == 'xmin':
                    g[idx] = 1.0
                    g[2*n + idx] = -1.0
                elif mode == 'xmax':
                    g[idx] = -1.0
                    g[2*n + idx] = -1.0
                elif mode == 'ymin':
                    g[n + idx] = 1.0
                    g[2*n + idx] = -1.0
                else:
                    g[n + idx] = -1.0
                    g[2*n + idx] = -1.0
                return lambda x: g

            for mode in ['xmin', 'xmax', 'ymin', 'ymax']:
                constraints.append({
                    'type': 'ineq',
                    'fun': make_cont_ineq(i, mode),
                    'jac': make_cont_jac(i, mode, 3*n)
                })

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        pair_indices = []
        for i in range(n):
            for j in range(i + 1, n):
                pair_indices.append((i, j))

        for i, j in pair_indices:
            def make_overlap_ineq(ii, jj):
                return lambda x: (x[ii] - x[jj])**2 + (x[n + ii] - x[n + jj])**2 - (x[2*n + ii] + x[2*n + jj])**2

            def make_overlap_jac(ii, jj, total_vars):
                def jac(x):
                    g = np.zeros(total_vars)
                    dx = x[ii] - x[jj]
                    dy = x[n + ii] - x[n + jj]
                    ri = x[2*n + ii]
                    rj = x[2*n + jj]
                    
                    g[ii] = 2 * dx
                    g[jj] = -2 * dx
                    g[n + ii] = 2 * dy
                    g[n + jj] = -2 * dy
                    g[2*n + ii] = -2 * (ri + rj)
                    g[2*n + jj] = -2 * (ri + rj)
                    return g
                return jac

            constraints.append({
                'type': 'ineq',
                'fun': make_overlap_ineq(i, j),
                'jac': make_overlap_jac(i, j, 3*n)
            })

        # Radius bounds
        bounds = [(0.01, 0.5) for _ in range(3*n)]
        # Center bounds
        for i in range(n):
            bounds[i] = (0.0, 1.0)
            bounds[n + i] = (0.0, 1.0)

        # Run SLSQP with strict maxiter to respect time budget
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_jac,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.status in [0, 4, 8]:
                opt_x = res.x
                c_opt = np.column_stack([opt_x[:n], opt_x[n:2*n]])
                r_opt = opt_x[2*n:]
                c_opt, r_opt = enforce_validity(c_opt, r_opt)
                if is_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            pass

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
