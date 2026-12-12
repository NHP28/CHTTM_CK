"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _validate_and_repair(centers, radii, n):
    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
    # Iterative repair for overlaps and boundaries
    for _ in range(50):
        changed = False
        # Boundaries
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1.0 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1.0 - centers[:, 1])
        radii = np.maximum(radii, 1e-5)
        
        # Overlaps
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                min_d = radii[i] + radii[j]
                if d < min_d:
                    if d < 1e-8:
                        dir_v = np.array([1.0, 0.0])
                    else:
                        dir_v = (centers[j] - centers[i]) / d
                    excess = min_d - d
                    centers[i] -= dir_v * (excess * 0.5)
                    centers[j] += dir_v * (excess * 0.5)
                    centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
                    changed = True
        if not changed:
            break
    return centers, radii

def _generate_initial_configs(n):
    configs = []
    
    # Config 1: Hexagonal-ish lattice with varied sizes
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    xs = np.linspace(r_base, 1 - r_base, k)
    ys = np.linspace(r_base, 1 - r_base, k)
    xx, yy = np.meshgrid(xs, ys)
    c = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    r = np.full(n, r_base)
    # Make some circles larger (e.g. corners and center)
    if n >= 4:
        r[0] = r_base * 1.5
        r[1] = r_base * 1.5
        r[2] = r_base * 1.5
        r[3] = r_base * 1.5
    configs.append((c, r))

    # Config 2: Random jittered grid with diverse radii
    np.random.seed(42)
    c = np.random.uniform(0.1, 0.9, size=(n, 2))
    r = np.random.uniform(0.03, 0.1, size=n)
    configs.append((c, r))

    # Config 3: Concentric rings / spiral pattern
    angles = np.linspace(0, 4 * np.pi, n)
    radii_spiral = np.linspace(0.1, 0.45, n)
    cx = 0.5 + radii_spiral * np.cos(angles) * 0.8
    cy = 0.5 + radii_spiral * np.sin(angles) * 0.8
    c = np.column_stack([cx, cy])
    r = np.linspace(0.08, 0.03, n)
    configs.append((c, r))

    return configs

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_score = -1.0
    best_centers = None
    best_radii = None

    configs = _generate_initial_configs(n)
    
    # Add perturbed versions
    extra_configs = []
    for c, r in configs:
        np.random.seed(int(time.time() * 1000) % 2**32)
        c_pert = c + np.random.normal(0, 0.02, c.shape)
        r_pert = r * np.random.uniform(0.8, 1.2, r.shape)
        extra_configs.append(_validate_and_repair(c_pert, r_pert, n))
    configs.extend(extra_configs)

    for c_init, r_init in configs:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        c_init, r_init = _validate_and_repair(c_init, r_init, n)
        
        x0 = np.concatenate([c_init.ravel(), r_init])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        
        # 1. Bounding box constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # x_i - r_i >= 0 => x_i - r_i >= 0
        # 1 - r_i - x_i >= 0
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
            # r_i > 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-5})

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def non_overlap(x, i=i, j=j):
                    xi, yi, ri = x[i], x[n + i], x[2*n + i]
                    xj, yj, rj = x[j], x[n + j], x[2*n + j]
                    dx = xi - xj
                    dy = yi - yj
                    return np.sqrt(dx*dx + dy*dy) - (ri + rj)
                cons.append({'type': 'ineq', 'fun': non_overlap})

        try:
            res = minimize(
                objective,
                x0,
                jac=obj_jac,
                method='SLSQP',
                constraints=cons,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                cur_centers = res.x[:2*n].reshape(n, 2)
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = _validate_and_repair(cur_centers, cur_radii, n)
                
                # Verify validity strictly
                valid = True
                # Check bounds
                if np.any(cur_radii <= 0) or np.any(cur_centers - cur_radii[:, None] < -1e-9) or np.any(cur_centers + cur_radii[:, None] > 1.0 + 1e-9):
                    valid = False
                # Check distances
                if valid:
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.linalg.norm(cur_centers[i] - cur_centers[j])
                            if d < cur_radii[i] + cur_radii[j] - 1e-9:
                                valid = False
                                break
                        if not valid:
                            break
                            
                if valid:
                    score = np.sum(cur_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = cur_centers.copy()
                        best_radii = cur_radii.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple valid grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = _validate_and_repair(centers, radii, n)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
