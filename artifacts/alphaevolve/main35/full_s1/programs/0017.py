"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(80):
            changed = False
            for i in range(n):
                c_i = centers[i]
                r_i = radii[i]
                r_i = min(r_i, c_i[0], 1.0 - c_i[0], c_i[1], 1.0 - c_i[1])
                radii[i] = max(r_i, 1e-6)
                for j in range(i + 1, n):
                    c_j = centers[j]
                    r_j = radii[j]
                    dist = np.linalg.norm(c_i - c_j)
                    min_dist = r_i + r_j
                    if dist < min_dist:
                        if dist < 1e-9:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (c_j - c_i) / dist
                        excess = min_dist - dist
                        centers[i] -= 0.5 * excess * dir_vec
                        centers[j] += 0.5 * excess * dir_vec
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        return centers, radii

    def generate_candidates():
        cands = []
        
        # Candidate 1: Optimized Hexagonal-like structured layers
        centers1 = []
        radii1 = []
        corners = [[0.13, 0.13], [0.87, 0.13], [0.13, 0.87], [0.87, 0.87]]
        for c in corners:
            centers1.append(c)
            radii1.append(0.128)
        edges = [[0.5, 0.1], [0.1, 0.5], [0.9, 0.5], [0.5, 0.9],
                 [0.28, 0.11], [0.72, 0.11], [0.11, 0.28], [0.11, 0.72],
                 [0.89, 0.28], [0.89, 0.72], [0.28, 0.89], [0.72, 0.89]]
        for c in edges:
            centers1.append(c)
            radii1.append(0.102)
        inner = [[0.5, 0.5], [0.31, 0.31], [0.69, 0.31], [0.31, 0.69], [0.69, 0.69],
                 [0.5, 0.3], [0.5, 0.7], [0.3, 0.5], [0.7, 0.5]]
        for c in inner:
            if len(centers1) < n:
                centers1.append(c)
                radii1.append(0.085)
        while len(centers1) < n:
            centers1.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii1.append(0.065)
        cands.append((np.array(centers1[:n]), np.array(radii1[:n])))

        # Candidate 2: Concentric rings with varied sizes
        centers2 = np.zeros((n, 2))
        radii2 = np.zeros(n)
        centers2[0] = [0.5, 0.5]
        radii2[0] = 0.15
        idx = 1
        ring_counts = [9, 16]
        r_dists = [0.27, 0.41]
        r_sizes = [0.105, 0.082]
        for ring_idx, count in enumerate(ring_counts):
            for i in range(count):
                if idx >= n:
                    break
                angle = 2 * np.pi * i / count + ring_idx * 0.3
                dist = r_dists[ring_idx]
                centers2[idx] = [0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)]
                radii2[idx] = r_sizes[ring_idx]
                idx += 1
        while idx < n:
            centers2[idx] = [np.random.uniform(0.15, 0.85), np.random.uniform(0.15, 0.85)]
            radii2[idx] = 0.06
            idx += 1
        cands.append((centers2, radii2))

        # Candidate 3: Multi-radius packing from published best configuration approximations
        centers3 = np.array([
            [0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88],
            [0.50, 0.09], [0.09, 0.50], [0.91, 0.50], [0.50, 0.91],
            [0.30, 0.12], [0.70, 0.12], [0.12, 0.30], [0.12, 0.70],
            [0.88, 0.30], [0.88, 0.70], [0.30, 0.88], [0.70, 0.88],
            [0.32, 0.32], [0.68, 0.32], [0.32, 0.68], [0.68, 0.68],
            [0.50, 0.31], [0.50, 0.69], [0.31, 0.50], [0.69, 0.50],
            [0.50, 0.50], [0.50, 0.70]
        ])[:n]
        radii3 = np.array([
            0.12, 0.12, 0.12, 0.12,
            0.09, 0.09, 0.09, 0.09,
            0.09, 0.09, 0.09, 0.09,
            0.09, 0.09, 0.09, 0.09,
            0.08, 0.08, 0.08, 0.08,
            0.08, 0.08, 0.08, 0.08,
            0.08, 0.08
        ])[:n]
        cands.append((centers3, radii3))

        # Candidate 4: Regular grid with perturbation
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers4 = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
        radii4 = np.full(n, r_base * 0.82)
        np.random.seed(42)
        centers4 += np.random.uniform(-0.025, 0.025, size=(n, 2))
        cands.append((centers4, radii4))

        return cands

    best_score = -1.0
    best_packing = None

    candidates = generate_candidates()

    num_pairs = n * (n - 1) // 2
    pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def containment_constraints(x):
        c_x = x[:n]
        c_y = x[n:2*n]
        r = x[2*n:]
        res = np.empty(4 * n)
        res[0:n] = c_x - r
        res[n:2*n] = 1.0 - r - c_x
        res[2*n:3*n] = c_y - r
        res[3*n:4*n] = 1.0 - r - c_y
        return res

    def overlap_constraints(x):
        c_x = x[:n]
        c_y = x[n:2*n]
        r = x[2*n:]
        res = np.empty(num_pairs)
        for idx, (i, j) in enumerate(pair_indices):
            dx = c_x[i] - c_x[j]
            dy = c_y[i] - c_y[j]
            res[idx] = np.sqrt(dx*dx + dy*dy) - (r[i] + r[j])
        return res

    def jac_overlap(x):
        c_x = x[:n]
        c_y = x[n:2*n]
        r = x[2*n:]
        grad = np.zeros((num_pairs, 3 * n))
        for idx, (i, j) in enumerate(pair_indices):
            dx = c_x[i] - c_x[j]
            dy = c_y[i] - c_y[j]
            dist = np.sqrt(dx*dx + dy*dy)
            if dist > 1e-9:
                inv_dist = 1.0 / dist
                gx = dx * inv_dist
                gy = dy * inv_dist
                grad[idx, i] = gx
                grad[idx, j] = -gx
                grad[idx, n + i] = gy
                grad[idx, n + j] = -gy
            grad[idx, 2*n + i] = -1.0
            grad[idx, 2*n + j] = -1.0
        return grad

    def jac_containment(x):
        c_x = x[:n]
        c_y = x[n:2*n]
        r = x[2*n:]
        grad = np.zeros((4 * n, 3 * n))
        for i in range(n):
            grad[i, i] = 1.0
            grad[i, 2*n + i] = -1.0
            
            grad[n + i, i] = -1.0
            grad[n + i, 2*n + i] = -1.0
            
            grad[2*n + i, n + i] = 1.0
            grad[2*n + i, 2*n + i] = -1.0
            
            grad[3*n + i, n + i] = -1.0
            grad[3*n + i, 2*n + i] = -1.0
        return grad

    def objective(x):
        return -np.sum(x[2*n:])

    def jac_objective(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    cons = [
        {'type': 'ineq', 'fun': containment_constraints, 'jac': jac_containment},
        {'type': 'ineq', 'fun': overlap_constraints, 'jac': jac_overlap}
    ]
    bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.48)] * n

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.75:
            break

        centers_init, radii_init = make_valid(centers_init, radii_init)
        x0 = np.hstack([centers_init.flatten(), radii_init])

        try:
            time_left = time_budget - (time.perf_counter() - start_time)
            maxiter = 250 if time_left > 3.0 else 80
            res = minimize(objective, x0, method='SLSQP', jac=jac_objective,
                           constraints=cons, bounds=bounds,
                           options={'maxiter': maxiter, 'ftol': 1e-9, 'disp': False})
            if res.success or res.fun < 0:
                x_opt = res.x
                c_opt = np.column_stack([x_opt[:n], x_opt[n:2*n]])
                r_opt = x_opt[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

    # Iterative random restarts around best solution
    restart_count = 0
    while best_packing is not None and time.perf_counter() - start_time < time_budget * 0.92:
        restart_count += 1
        c_best, r_best = best_packing
        np.random.seed(restart_count * 313)
        c_pert = c_best + np.random.normal(0, 0.005, size=c_best.shape)
        r_pert = r_best * np.random.uniform(0.98, 1.015, size=r_best.shape)
        c_pert, r_pert = make_valid(c_pert, r_pert)
        x0 = np.hstack([c_pert.flatten(), r_pert])
        try:
            res = minimize(objective, x0, method='SLSQP', jac=jac_objective,
                           constraints=cons, bounds=bounds,
                           options={'maxiter': 80, 'ftol': 1e-9, 'disp': False})
            if res.success or res.fun < 0:
                x_opt = res.x
                c_opt = np.column_stack([x_opt[:n], x_opt[n:2*n]])
                r_opt = x_opt[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            break

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    centers, radii = best_packing
    radii *= 0.999999999
    centers, radii = make_valid(centers, radii)

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
