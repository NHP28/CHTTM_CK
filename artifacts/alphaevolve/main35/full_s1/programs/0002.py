"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(30):
            changed = False
            for i in range(n):
                c_i = centers[i]
                r_i = radii[i]
                # Boundary constraints
                r_i = min(r_i, c_i[0], 1.0 - c_i[0], c_i[1], 1.0 - c_i[1])
                radii[i] = max(r_i, 1e-6)
                # Overlap constraints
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
                        # Push apart
                        centers[i] -= 0.5 * excess * dir_vec
                        centers[j] += 0.5 * excess * dir_vec
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        return centers, radii

    def generate_candidates():
        cands = []
        # Candidate 1: Grid with varying sizes
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / k
        centers1 = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
        radii1 = np.full(n, r_base * 0.9)
        # Make some corners/edges larger
        for i in range(n):
            x, y = centers1[i]
            dist_edge = min(x, 1-x, y, 1-y)
            if dist_edge < 0.2:
                radii1[i] *= 1.2
        cands.append((centers1, radii1))

        # Candidate 2: Hexagonal-like / perturbed grid
        np.random.seed(42)
        centers2 = centers1 + np.random.uniform(-0.02, 0.02, size=(n, 2))
        radii2 = np.full(n, r_base * 0.85)
        cands.append((centers2, radii2))

        # Candidate 3: Concentric / ring structure
        centers3 = np.zeros((n, 2))
        radii3 = np.zeros(n)
        centers3[0] = [0.5, 0.5]
        radii3[0] = 0.2
        rem = n - 1
        angle_step = 2 * np.pi / rem
        for i in range(rem):
            angle = i * angle_step
            dist = 0.35
            centers3[i+1] = [0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)]
            radii3[i+1] = 0.12
        cands.append((centers3, radii3))

        # Candidate 4: Random valid start
        centers4 = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii4 = np.full(n, 0.05)
        cands.append((centers4, radii4))

        return cands

    best_score = -1.0
    best_packing = None

    candidates = generate_candidates()

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        centers_init, radii_init = make_valid(centers_init, radii_init)
        x0 = np.hstack([centers_init.flatten(), radii_init])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])

        def jac_objective(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        # 1. Containment: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # i.e., x_i - r_i >= 0, 1 - r_i - x_i >= 0
        def containment_constraints(x):
            c_x = x[:n]
            c_y = x[n:2*n]
            r = x[2*n:]
            res = np.zeros(4 * n)
            res[0:n] = c_x - r
            res[n:2*n] = 1.0 - r - c_x
            res[2*n:3*n] = c_y - r
            res[3*n:4*n] = 1.0 - r - c_y
            return res

        # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
        num_pairs = n * (n - 1) // 2
        pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]

        def overlap_constraints(x):
            c_x = x[:n]
            c_y = x[n:2*n]
            r = x[2*n:]
            res = np.zeros(num_pairs)
            for idx, (i, j) in enumerate(pair_indices):
                dx = c_x[i] - c_x[j]
                dy = c_y[i] - c_y[j]
                dist = np.sqrt(dx*dx + dy*dy)
                res[idx] = dist - (r[i] + r[j])
            return res

        cons.append({'type': 'ineq', 'fun': containment_constraints})
        cons.append({'type': 'ineq', 'fun': overlap_constraints})

        # Bounds: radii >= 1e-5, centers in [0, 1]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            time_left = time_budget - (time.perf_counter() - start_time)
            maxiter = 100 if time_left > 3.0 else 30
            res = minimize(objective, x0, method='SLSQP', jac=jac_objective,
                           constraints=cons, bounds=bounds,
                           options={'maxiter': maxiter, 'ftol': 1e-6})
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

    if best_packing is None:
        # Fallback
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    # Final safety shrink to ensure strict compliance
    centers, radii = best_packing
    radii *= 0.999999
    centers, radii = make_valid(centers, radii)

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
