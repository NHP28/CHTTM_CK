"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def _make_valid(centers, radii, n):
    # Ensure centers are strictly inside and radii positive
    for _ in range(50):
        # Clip centers
        for i in range(n):
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        
        # Check overlaps
        overlap_found = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    overlap_found = True
                    # Shrink both slightly
                    factor = 0.99 * dist / max(min_dist, 1e-12)
                    radii[i] *= factor
                    radii[j] *= factor
        if not overlap_found:
            break
    # Final exact containment & overlap adjustment
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            if dist < radii[i] + radii[j] and dist > 1e-12:
                scale = dist / (radii[i] + radii[j])
                radii[i] *= scale * 0.99999
                radii[j] *= scale * 0.99999
    return centers, radii

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_sum = -1.0
    best_centers = None
    best_radii = None

    # Fallback init
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / k
    default_centers = np.array([[(2 * i + 1) * r_init, (2 * j + 1) * r_init] for i in range(k) for j in range(k)][:n])
    default_radii = np.full(n, r_init * 0.9)
    best_centers, best_radii = _make_valid(default_centers, default_radii, n)
    best_sum = np.sum(best_radii)

    def generate_initial_guess(seed):
        rng = np.random.default_rng(seed)
        c = np.zeros((n, 2))
        rad = np.zeros(n)
        
        # Give some circles specific corner/edge roles
        if n >= 4:
            # 4 corners
            c[0] = [0.15, 0.15]; rad[0] = 0.12
            c[1] = [0.85, 0.15]; rad[1] = 0.12
            c[2] = [0.15, 0.85]; rad[2] = 0.12
            c[3] = [0.85, 0.85]; rad[3] = 0.12
            start_idx = 4
        else:
            start_idx = 0

        for i in range(start_idx, n):
            c[i] = rng.uniform(0.2, 0.8, size=2)
            rad[i] = rng.uniform(0.04, 0.10)
            
        c, rad = _make_valid(c, rad, n)
        return np.hstack([c.flatten(), rad])

    # Objective: maximize sum of radii -> minimize negative sum
    def objective(x):
        return -np.sum(x[2*n:])

    def obj_grad(x):
        grad = np.zeros(3*n)
        grad[2*n:] = -1.0
        return grad

    # Constraints
    # 1. Containment: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
    # 2. Non-overlap: dist(i, j) >= r_i + r_j
    def constraint_containment(x):
        c = x[:2*n].reshape((n, 2))
        r = x[2*n:]
        res = []
        for i in range(n):
            res.append(c[i, 0] - r[i])
            res.append(1.0 - c[i, 0] - r[i])
            res.append(c[i, 1] - r[i])
            res.append(1.0 - c[i, 1] - r[i])
            res.append(r[i] - 1e-5) # radius positive
        return np.array(res)

    def constraint_overlap(x):
        c = x[:2*n].reshape((n, 2))
        r = x[2*n:]
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                res.append(dist - (r[i] + r[j]))
        return np.array(res)

    cons = [
        {'type': 'ineq', 'fun': constraint_containment},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        x0 = generate_initial_guess(seed)
        seed += 1

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=cons,
                options={'maxiter': 100, 'ftol': 1e-4}
            )
            if res.success or res.fun < -best_sum:
                x_opt = res.x
                c_opt = x_opt[:2*n].reshape((n, 2))
                r_opt = x_opt[2*n:]
                c_opt, r_opt = _make_valid(c_opt, r_opt, n)
                curr_sum = np.sum(r_opt)
                if curr_sum > best_sum:
                    best_sum = curr_sum
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
