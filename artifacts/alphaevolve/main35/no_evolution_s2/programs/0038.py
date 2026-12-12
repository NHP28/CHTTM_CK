"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(50):
            changed = False
            for i in range(n):
                r_i = radii[i]
                c_i = centers[i]
                # Box constraints
                r_i = min(r_i, c_i[0], 1.0 - c_i[0], c_i[1], 1.0 - c_i[1])
                radii[i] = max(1e-6, r_i)
                # Boundary clamping
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])

            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        changed = True
                        if dist < 1e-12:
                            direction = np.array([1.0, 0.0])
                        else:
                            direction = diff / dist
                        overlap = min_dist - dist
                        centers[i] += direction * (overlap * 0.5)
                        centers[j] -= direction * (overlap * 0.5)
            if not changed:
                break
        
        # Final shrink to guarantee strict validity
        for _ in range(20):
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if dist < sum_r:
                        scale = dist / sum_r
                        radii[i] *= scale * 0.999999
                        radii[j] *= scale * 0.999999
        return centers, radii

    def generate_candidates():
        cands = []
        # 1. Grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        cands.append(make_valid(centers, radii))

        # 2. Hexagonal / perturbed
        np.random.seed(42)
        for _ in range(5):
            centers = np.random.uniform(0.2, 0.8, size=(n, 2))
            radii = np.random.uniform(0.05, 0.15, size=(n,))
            cands.append(make_valid(centers, radii))

        # 3. Corner-favored structures
        for scale_factor in [0.9, 0.95, 0.98]:
            centers = np.random.rand(n, 2)
            # Put 4 in corners
            if n >= 4:
                centers[0] = [0.1, 0.1]
                centers[1] = [0.9, 0.1]
                centers[2] = [0.1, 0.9]
                centers[3] = [0.9, 0.9]
            radii = np.full(n, 0.08)
            cands.append(make_valid(centers, radii))

        return cands

    best_centers, best_radii = None, None
    best_score = -1.0

    candidates = generate_candidates()

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break

        x0 = np.hstack([centers_init.flatten(), radii_init])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        # 1. Box constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # 2. Non-overlap: dist(i, j) >= r_i + r_j
        
        cons = []
        # Box constraints as non-linear or simple bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        def non_overlap_constr(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        def box_constr(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            res = []
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - r[i] - c[i, 0])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - r[i] - c[i, 1])
            return np.array(res)

        cons.append({'type': 'ineq', 'fun': non_overlap_constr})
        cons.append({'type': 'ineq', 'fun': box_constr})

        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', jac=obj_grad,
                constraints=cons, bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt.copy()
                    best_radii = r_opt.copy()
        except Exception:
            pass

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
