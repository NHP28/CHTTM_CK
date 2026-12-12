"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _validate(centers, radii, n):
    tol = 1e-9
    if centers.shape != (n, 2) or radii.shape != (n,):
        return False
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
        return False
    if np.any(radii <= 0):
        return False
    if np.any(centers[:, 0] - radii < -tol) or np.any(centers[:, 0] + radii > 1 + tol):
        return False
    if np.any(centers[:, 1] - radii < -tol) or np.any(centers[:, 1] + radii > 1 + tol):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            if dist < radii[i] + radii[j] - tol:
                return False
    return True

def _make_valid(centers, radii, n):
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    tol = 1e-7
    for _ in range(50):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                min_d = radii[i] + radii[j]
                if d < min_d - 1e-12:
                    if d < 1e-8:
                        dir_v = np.array([1.0, 0.0])
                    else:
                        dir_v = (centers[j] - centers[i]) / d
                    excess = (min_d - d) / 2.0 + 1e-9
                    centers[i] -= dir_v * excess
                    centers[j] += dir_v * excess
                    changed = True
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        if not changed:
            break
    for _ in range(20):
        for i in range(n):
            max_r = min(centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for j in range(n):
                if i != j:
                    d = np.linalg.norm(centers[i] - centers[j])
                    max_r = min(max_r, d - radii[j])
            if max_r > radii[i]:
                radii[i] = max_r
    # Ensure strict validity
    for _ in range(20):
        valid = True
        for i in range(n):
            r_i = radii[i]
            if centers[i, 0] - r_i < 0 or centers[i, 0] + r_i > 1 or centers[i, 1] - r_i < 0 or centers[i, 1] + r_i > 1:
                radii[i] *= 0.999
                valid = False
            for j in range(i + 1, n):
                if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j]:
                    radii[i] *= 0.999
                    radii[j] *= 0.999
                    valid = False
        if valid:
            break
    return centers, radii

def _generate_candidate(n, seed):
    rng = np.random.default_rng(seed)
    # Different seed strategies
    strat = seed % 4
    if strat == 0:
        # Hexagonal-ish grid
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        if len(centers) < n:
            extra = rng.uniform(0.2, 0.8, (n - len(centers), 2))
            centers = np.vstack([centers, extra])
        radii = np.full(n, 0.05) + rng.uniform(0.0, 0.02, n)
    elif strat == 1:
        # Concentric / ring + random
        centers = []
        # corners
        centers.append([0.15, 0.15])
        centers.append([0.85, 0.15])
        centers.append([0.15, 0.85])
        centers.append([0.85, 0.85])
        while len(centers) < n:
            centers.append([rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)])
        centers = np.array(centers[:n])
        radii = rng.uniform(0.04, 0.08, n)
    elif strat == 2:
        # Random with larger circles favored
        centers = rng.uniform(0.1, 0.9, (n, 2))
        radii = rng.uniform(0.03, 0.09, n)
    else:
        # Perturbed regular
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        centers += rng.normal(0, 0.02, centers.shape)
        radii = np.full(n, r * 0.9)

    return _make_valid(centers, radii, n)

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_centers = None
    best_radii = None
    best_score = -1.0

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        centers, radii = _generate_candidate(n, seed)
        seed += 1

        x0 = np.concatenate([centers.ravel(), radii])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def obj(x):
            return -np.sum(x[2*n:])

        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        cons = []
        # Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if idx == 2*i else (-1.0 if idx == 2*n+i else 0.0) for idx in range(3*n)])})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if idx == 2*i else (-1.0 if idx == 2*n+i else 0.0) for idx in range(3*n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([1.0 if idx == 2*i+1 else (-1.0 if idx == 2*n+i else 0.0) for idx in range(3*n)])})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n+i],
                         'jac': lambda x, i=i: np.array([-1.0 if idx == 2*i+1 else (-1.0 if idx == 2*n+i else 0.0) for idx in range(3*n)])})
            # r_i > 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - 1e-4,
                         'jac': lambda x, i=i: np.array([1.0 if idx == 2*n+i else 0.0 for idx in range(3*n)])})

        # Distance constraints between pairs
        for i in range(n):
            for j in range(i + 1, n):
                def dist_constr(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n+i] + x[2*n+j])

                def dist_jac(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    d = np.sqrt(dx*dx + dy*dy)
                    if d < 1e-12:
                        d = 1e-12
                    grad = np.zeros_like(x)
                    grad[2*i] = dx / d
                    grad[2*i+1] = dy / d
                    grad[2*j] = -dx / d
                    grad[2*j+1] = -dy / d
                    grad[2*n+i] = -1.0
                    grad[2*n+j] = -1.0
                    return grad

                cons.append({'type': 'ineq', 'fun': dist_constr, 'jac': dist_jac})

        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = minimize(obj, x0, method='SLSQP', jac=obj_jac, constraints=cons, bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                sol_centers = res.x[:2*n].reshape((n, 2))
                sol_radii = res.x[2*n:]
                sol_centers, sol_radii = _make_valid(sol_centers, sol_radii, n)
                if _validate(sol_centers, sol_radii, n):
                    score = np.sum(sol_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = sol_centers.copy()
                        best_radii = sol_radii.copy()
        except Exception:
            continue

        if time.perf_counter() - start_time > time_budget * 0.85:
            break

    if best_centers is None or not _validate(best_centers, best_radii, n):
        # Fallback to simple valid grid if optimization failed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * r + 0.05, (2 * j + 1) * r + 0.05] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_centers, best_radii = _make_valid(centers, radii, n)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
