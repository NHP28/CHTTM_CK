"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_candidate_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-like staggered rows
        centers = []
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        dy = 1.0 / max(1, rows + 1)
        dx = 1.0 / max(1, cols + 1)
        
        idx = 0
        for i in range(rows):
            y = (i + 1) * dy
            offset = (dx / 2.0) if (i % 2 == 1) else 0.0
            for j in range(cols):
                if idx >= n:
                    break
                x = (j + 1) * dx + offset
                centers.append([x, y])
                idx += 1
        centers = np.array(centers[:n], dtype=float)
        
        # Vary radii: larger near corners/center, smaller elsewhere
        dist_center = np.linalg.norm(centers - 0.5, axis=1)
        radii = np.clip(0.12 - 0.08 * dist_center, 0.02, 0.15)
        # Ensure they fit inside
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1.0 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1.0 - centers[:, 1])
        layouts.append((centers, radii))
        
        # Layout 2: Random diverse radii + uniform grid perturbed
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        c_list = []
        r_list = []
        np.random.seed(42)
        for i in range(k):
            for j in range(k):
                if len(c_list) >= n:
                    break
                x = (i + 0.5) / k + np.random.uniform(-0.02, 0.02)
                y = (j + 0.5) / k + np.random.uniform(-0.02, 0.02)
                c_list.append([x, y])
                # mix large and small
                r_list.append(r_base * np.random.uniform(0.7, 1.3))
        centers2 = np.clip(np.array(c_list[:n]), 0.05, 0.95)
        radii2 = np.array(r_list[:n])
        # clamp radii to boundaries
        for i in range(n):
            radii2[i] = min(radii2[i], centers2[i, 0], 1 - centers2[i, 0], centers2[i, 1], 1 - centers2[i, 1])
        layouts.append((centers2, radii2))

        # Layout 3: Corner-heavy and edge-heavy sizes
        centers3 = np.random.uniform(0.1, 0.9, size=(n, 2))
        radii3 = np.full(n, 0.05)
        layouts.append((centers3, radii3))
        
        return layouts

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vector_to_pack(x_vec, n):
        centers = x_v := x_vec[:2*n].reshape((n, 2))
        radii = x_vec[2*n:]
        return centers, radii

    def optimize_layout(centers, radii, time_limit):
        n = len(radii)
        x0 = pack_to_vector(centers, radii)

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        def objective_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints:
        # 1. Boundary: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        # 2. Overlap: dist(c_i, c_j) - (r_i + r_j) >= 0 for i < j
        
        def constraints_fun(x):
            c, r = vector_to_pack(x, n)
            cons = []
            # Boundary
            for i in range(n):
                cons.append(c[i, 0] - r[i])
                cons.append(1.0 - c[i, 0] - r[i])
                cons.append(c[i, 1] - r[i])
                cons.append(1.0 - c[i, 1] - r[i])
                cons.append(r[i] - 1e-5) # radius positive
            # Overlap
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    cons.append(dist - (r[i] + r[j]))
            return np.array(cons)

        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        # Run SLSQP with time check / iteration limit
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_grad,
                constraints={'type': 'ineq', 'fun': constraints_fun},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < objective(x0):
                c_opt, r_opt = vector_to_pack(res.x, n)
                return c_opt, r_opt
        except Exception:
            pass
        return centers, radii

    def make_valid(centers, radii):
        # Scale back radii slightly and clamp to ensure strict validity with tolerance 1e-9
        n = len(radii)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        
        # Iteratively push apart overlapping circles and adjust radii
        for _ in range(50):
            changed = False
            for i in range(n):
                # boundary check
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j] + 1e-8
                    if dist < min_dist:
                        changed = True
                        if dist < 1e-8:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = diff / dist
                        overlap = min_dist - dist
                        # push apart
                        centers[i] += dir_vec * (overlap * 0.5)
                        centers[j] -= dir_vec * (overlap * 0.5)
                        # shrink slightly
                        radii[i] *= 0.995
                        radii[j] *= 0.995
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        
        # Final safety shrink
        radii *= 0.999
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    layouts = generate_candidate_layouts(n)
    best_packing = None
    best_score = -1.0

    # Try optimizing layouts within time budget
    time_allocated_per_layout = min(1.5, (time_budget - 0.2) / max(1, len(layouts)))
    
    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget - 0.2:
            break
        c_opt, r_opt = optimize_layout(centers, radii, time_allocated_per_layout)
        c_valid, r_valid = make_valid(c_opt, r_opt)
        score = np.sum(r_valid)
        if score > best_score:
            best_score = score
            best_packing = (c_valid, r_valid)

    # If time remains, do local random restarts from best packing
    while time.perf_counter() - start_time < time_budget - 0.3:
        if best_packing is None:
            break
        c_curr, r_curr = best_packing
        # perturb
        np.random.seed()
        c_pert = c_curr + np.random.normal(0, 0.01, size=c_curr.shape)
        r_pert = r_curr * np.random.uniform(0.95, 1.05, size=r_curr.shape)
        c_opt, r_opt = optimize_layout(c_pert, r_pert, 0.5)
        c_valid, r_valid = make_valid(c_opt, r_opt)
        score = np.sum(r_valid)
        if score > best_score:
            best_score = score
            best_packing = (c_valid, r_valid)

    if best_packing is None:
        # Fallback to initial simple grid valid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
