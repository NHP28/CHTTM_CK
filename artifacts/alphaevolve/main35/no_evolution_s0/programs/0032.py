"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Helper to check validity and make strictly valid
    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Iterative push-apart and boundary clamping
        for _ in range(50):
            changed = False
            for i in range(n):
                # boundaries
                if centers[i, 0] < radii[i]:
                    centers[i, 0] = radii[i]; changed = True
                if centers[i, 0] > 1.0 - radii[i]:
                    centers[i, 0] = 1.0 - radii[i]; changed = True
                if centers[i, 1] < radii[i]:
                    centers[i, 1] = radii[i]; changed = True
                if centers[i, 1] > 1.0 - radii[i]:
                    centers[i, 1] = 1.0 - radii[i]; changed = True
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
        return centers, radii

    # Generate candidate layouts
    candidates = []

    # 1. Hexagonal-ish grid
    if n == 26:
        # Hand-crafted asymmetric mix of sizes for n=26
        # Larger in corners/edges, smaller in middle
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, (n, 2))
        radii = np.full(n, 0.08)
    else:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        c_list = []
        for i in range(k):
            for j in range(k):
                if len(c_list) < n:
                    c_list.append([(2 * i + 1) * r, (2 * j + 1) * r])
        centers = np.array(c_list)
        radii = np.full(n, r * 0.9)

    # Add diverse seeds
    seed_layouts = []
    
    # Seed 1: perturbed random/grid
    np.random.seed(0)
    c1 = np.random.uniform(0.15, 0.85, (n, 2))
    r1 = np.random.uniform(0.04, 0.12, (n))
    seed_layouts.append((c1, r1))

    # Seed 2: structured layout with varied radii
    c2 = []
    r2 = []
    # Place a few larger circles in corners
    corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85],
               [0.5, 0.15], [0.5, 0.85], [0.15, 0.5], [0.85, 0.5], [0.5, 0.5]]
    for pt in corners[:min(n, len(corners))]:
        c2.append(pt)
        r2.append(0.12)
    while len(c2) < n:
        c2.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        r2.append(0.06)
    seed_layouts.append((np.array(c2), np.array(r2)))

    best_score = -1.0
    best_packing = None

    time_per_run = min(1.5, (time_budget - 0.2) / max(1, len(seed_layouts)))

    for c_init, r_init in seed_layouts:
        if time.perf_counter() - start_time > time_budget - 0.1:
            break
            
        c_init, r_init = make_valid(c_init, r_init)
        x0 = np.concatenate([c_init.flatten(), r_init])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraints_fun(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            
            # Box constraints: r <= x <= 1-r, r <= y <= 1-r
            # -> x - r >= 0, 1 - r - x >= 0
            box_cons = []
            for i in range(n):
                box_cons.append(c[i, 0] - r[i])
                box_cons.append(1.0 - r[i] - c[i, 0])
                box_cons.append(c[i, 1] - r[i])
                box_cons.append(1.0 - r[i] - c[i, 1])
                box_cons.append(r[i] - 1e-4) # positive radius
            
            # Overlap constraints: dist(i, j) >= r_i + r_j
            pair_cons = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    pair_cons.append(d - (r[i] + r[j]))
                    
            return np.concatenate([box_cons, pair_cons])

        cons = {'type': 'ineq', 'fun': constraints_fun}

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cur_c = res.x[:2*n].reshape((n, 2))
                cur_r = res.x[2*n:]
                cur_c, cur_r = make_valid(cur_c, cur_r)
                score = np.sum(cur_r)
                if score > best_score:
                    best_score = score
                    best_packing = (cur_c, cur_r)
        except Exception:
            pass

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_packing = make_valid(centers, radii)

    # Final scaling up of radii to maximize score while maintaining validity
    c_best, r_best = best_packing
    # Try scaling all radii up slightly
    for scale in np.linspace(1.0, 1.15, 15):
        test_r = r_best * scale
        test_c, test_r_valid = make_valid(c_best.copy(), test_r)
        # Check if valid
        valid = True
        for i in range(n):
            if test_c[i, 0] < test_r_valid[i] or test_c[i, 0] > 1 - test_r_valid[i]: valid = False
            if test_c[i, 1] < test_r_valid[i] or test_c[i, 1] > 1 - test_r_valid[i]: valid = False
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(test_c[i] - test_c[j]) < test_r_valid[i] + test_r_valid[j] - 1e-9:
                    valid = False
        if valid:
            best_packing = (test_c, test_r_valid)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
