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
                for d in [0, 1]:
                    if centers[i, d] - radii[i] < 0:
                        centers[i, d] = radii[i]
                        changed = True
                    if centers[i, d] + radii[i] > 1:
                        centers[i, d] = 1.0 - radii[i]
                        changed = True
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.sqrt(np.sum(diff**2))
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        changed = True
                        if dist < 1e-12:
                            dir_v = np.array([1.0, 0.0])
                        else:
                            dir_v = diff / dist
                        overlap = min_dist - dist
                        centers[i] += dir_v * (overlap * 0.5)
                        centers[j] -= dir_v * (overlap * 0.5)
            if not changed:
                break
        
        # Shrink slightly to satisfy strict inequalities
        radii = radii * 0.99999
        return centers, radii

    def get_objective(n):
        def obj(x):
            # maximize sum of radii -> minimize negative sum
            return -np.sum(x[2*n:])
        return obj

    def get_constraints(n):
        cons = []
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx] - x[2*n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx] - x[2*n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx+1] - x[2*n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx+1] - x[2*n + idx]})
        
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def non_overlap(x, idx1=i, idx2=j):
                    dx = x[2*idx1] - x[2*idx2]
                    dy = x[2*idx1+1] - x[2*idx2+1]
                    dist = np.sqrt(dx*dx + dy*dy)
                    return dist - (x[2*n + idx1] + x[2*n + idx2])
                cons.append({'type': 'ineq', 'fun': non_overlap})
        return cons

    def generate_initial_guess(n, seed):
        np.random.seed(seed)
        # Mix of large and small circles
        radii = np.random.uniform(0.04, 0.12, n)
        centers = np.random.uniform(0.1, 0.9, (n, 2))
        return np.concatenate([centers.flatten(), radii])

    best_score = -1.0
    best_centers = None
    best_radii = None

    # Fallback initial packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / k
    fallback_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r * 0.9)
    best_centers, best_radii = fallback_centers, fallback_radii
    best_score = np.sum(best_radii)

    constraints = get_constraints(n)
    objective = get_objective(n)

    bounds = []
    for i in range(n):
        bounds.extend([(0.0, 1.0), (0.0, 1.0)])
    for i in range(n):
        bounds.append((0.01, 0.4))

    seed = 0
    while time.perf_counter() - start_time < time_budget - 0.5:
        x0 = generate_initial_guess(n, seed)
        seed += 1
        
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints,
                           options={'maxiter': 100, 'ftol': 1e-4})
            if res.success or res.fun < 0:
                centers = res.x[:2*n].reshape((n, 2))
                radii = res.x[2*n:]
                centers, radii = make_valid(centers, radii)
                
                # Check validity
                valid = True
                score = np.sum(radii)
                for i in range(n):
                    if radii[i] <= 0:
                        valid = False
                    if centers[i, 0] - radii[i] < -1e-8 or centers[i, 0] + radii[i] > 1.0 + 1e-8:
                        valid = False
                    if centers[i, 1] - radii[i] < -1e-8 or centers[i, 1] + radii[i] > 1.0 + 1e-8:
                        valid = False
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.sqrt(np.sum((centers[i] - centers[j])**2))
                        if dist < radii[i] + radii[j] - 1e-8:
                            valid = False
                
                if valid and score > best_score:
                    best_score = score
                    best_centers = centers
                    best_radii = radii
        except Exception:
            pass

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
