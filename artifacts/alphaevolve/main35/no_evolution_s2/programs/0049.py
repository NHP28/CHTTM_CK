"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def validate_and_fix(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Force non-overlap by iteratively adjusting radii and pushing apart slightly
        for _ in range(50):
            changed = False
            for i in range(n):
                # Boundary constraints
                max_r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                if radii[i] > max_r:
                    radii[i] = max_r
                    changed = True
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        if d > 1e-12:
                            overlap = sum_r - d
                            # proportional adjustment
                            correction = overlap * 0.51
                            dir_vec = (centers[j] - centers[i]) / d
                            centers[i] -= dir_vec * correction
                            centers[j] += dir_vec * correction
                            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
                        radii[i] *= 0.99
                        radii[j] *= 0.99
                        changed = True
            if not isinstance(centers, np.ndarray):
                break
        # Final strict boundary clip
        radii = np.minimum(radii, np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]), np.minimum(centers[:, 1], 1 - centers[:, 1])))
        radii = np.maximum(radii, 1e-5)
        return centers, radii

    def objective(x):
        # We maximize sum of radii, so minimize negative sum
        return -np.sum(x[2*n:])

    def constraints(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Boundary constraints: r <= cx <= 1-r, r <= cy <= 1-r
        for i in range(n):
            cx, cy = centers[i]
            r = radii[i]
            cons.append(cx - r)
            cons.append(1 - r - cx)
            cons.append(cy - r)
            cons.append(1 - r - cy)
            cons.append(r - 1e-4) # r > 0

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
                
        return np.array(cons)

    # Generate initial guesses
    np.random.seed(42)
    
    # Candidate 1: Mixed sizes (larger in corners and center, smaller elsewhere)
    def get_initial_1():
        centers = np.random.uniform(0.15, 0.85, (n, 2))
        # Place some in corners
        if n >= 4:
            centers[0] = [0.15, 0.15]
            centers[1] = [0.85, 0.15]
            centers[2] = [0.15, 0.85]
            centers[3] = [0.85, 0.85]
        radii = np.ones(n) * 0.08
        if n >= 4:
            radii[0:4] = 0.13
        return np.hstack([centers.flatten(), radii])

    # Candidate 2: Perturbed grid with varied radii
    def get_initial_2():
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        pts = []
        for i in range(k):
            for j in range(k):
                if len(pts) < n:
                    pts.append([(i + 0.5) / k, (j + 0.5) / k])
        centers = np.array(pts[:n])
        centers += np.random.normal(0, 0.02, centers.shape)
        radii = np.full(n, r_base)
        # Make some larger, some smaller
        for i in range(n):
            radii[i] = r_base * (0.8 + 0.4 * (i % 3))
        return np.hstack([centers.flatten(), radii])

    # Candidate 3: Hexagonal-like arrangement
    def get_initial_3():
        centers = []
        radii = []
        y = 0.1
        row = 0
        while len(centers) < n:
            x_start = 0.1 if row % 2 == 0 else 0.2
            x = x_start
            while x <= 0.9 and len(centers) < n:
                centers.append([x, y])
                radii.append(0.08 + 0.02 * (row % 2))
                x += 0.22
            y += 0.18
            row += 1
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.06)
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        return np.hstack([centers.flatten(), radii])

    initial_guesses = [get_initial_1(), get_initial_2(), get_initial_3()]

    for x0 in initial_guesses:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        try:
            # First phase: SLSQP optimization with inequality constraints
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints},
                options={'maxiter': 150, 'ftol': 1e-4}
            )
            if res.success or res.fun < 0:
                x_res = res.x
                c_res = x_res[:2*n].reshape((n, 2))
                r_res = x_res[2*n:]
                c_res, r_res = validate_and_fix(c_res, r_res)
                score = np.sum(r_res)
                if score > best_score:
                    best_score = score
                    best_packing = (c_res, r_res)
        except Exception:
            pass

    # Fallback if optimization failed completely
    if best_packing is None:
        c, r = validate_and_fix(initial_guesses[0][:2*n].reshape((n, 2)), initial_guesses[0][2*n:])
        best_packing = (c, r)

    # Try random restarts with the best found structure if time permits
    while time.perf_counter() - start_time < time_budget * 0.85:
        if best_packing is None:
            break
        c_base, r_base = best_packing
        x0 = np.hstack([(c_base + np.random.normal(0, 0.01, c_base.shape)).flatten(), r_base * np.random.uniform(0.95, 1.05, r_base.shape)])
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints},
                options={'maxiter': 80, 'ftol': 1e-4}
            )
            if res.success or res.fun < 0:
                c_res, r_res = validate_and_fix(res.x[:2*n].reshape((n, 2)), res.x[2*n:])
                score = np.sum(r_res)
                if score > best_score:
                    best_score = score
                    best_packing = (c_res, r_res)
        except Exception:
            break

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
