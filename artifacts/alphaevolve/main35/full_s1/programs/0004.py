"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate structured multi-radius candidate packings for n=26
    candidates = []
    
    # 1. Hexagonal/close-packed layout with varied sizes
    def get_structured_layout(seed_val):
        np.random.seed(seed_val)
        # Start with a near-optimal layout for 26 circles (e.g. layers: corners, mid-edges, center rings)
        # Let's generate circle centers using a perturbed hexagonal grid + varied radii
        k = int(np.ceil(np.sqrt(n)))
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    # Hexagonal offset for odd rows
                    x = (i + 0.5 + (0.25 if j % 2 == 1 else 0.0)) / (k + 0.5)
                    y = (j + 0.5) / (k + 0.5)
                    x = np.clip(x, 0.08, 0.92)
                    y = np.clip(y, 0.08, 0.92)
                    centers.append([x, y])
                    # Larger near corners/edges or mixed
                    d = max(abs(x - 0.5), abs(y - 0.5))
                    radii.append(0.08 + 0.04 * d)
        
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        # Add small random jitter
        centers += np.random.normal(0, 0.015, size=centers.shape)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    # Generate a few candidates with different seeds / strategies
    for s in [42, 123, 999, 2024, 777]:
        c, r = get_structured_layout(s)
        candidates.append((c, r))

    # Also add a purely random layout with larger radii bounds
    np.random.seed(1337)
    c_rand = np.random.uniform(0.1, 0.9, size=(n, 2))
    r_rand = np.full(n, 0.08)
    candidates.append((c_rand, r_rand))

    best_packing = None
    best_score = -1.0

    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.75:
            break

        x0 = np.concatenate([centers_init.flatten(), radii_init.flatten()])

        # Objective: maximize sum of radii -> minimize negative sum
        def objective(v):
            return -np.sum(v[2*n:])

        # Constraints
        def constraint_box(v):
            c = v[:2*n].reshape((n, 2))
            r = v[2*n:]
            res = np.empty(4 * n)
            res[0::4] = c[:, 0] - r
            res[1::4] = 1.0 - r - c[:, 0]
            res[2::4] = c[:, 1] - r
            res[3::4] = 1.0 - r - c[:, 1]
            return res

        # Fast vectorised overlap constraint
        pair_i, pair_j = np.triu_indices(n, k=1)
        def constraint_overlap(v):
            c = v[:2*n].reshape((n, 2))
            r = v[2*n:]
            diff = c[pair_i] - c[pair_j]
            dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16)
            return dist - (r[pair_i] + r[pair_j])

        cons = [
            {'type': 'ineq', 'fun': constraint_box},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        # SLSQP optimization
        try:
            res = minimize(
                objective, x0, method='SLSQP', constraints=cons,
                options={'maxiter': 250, 'ftol': 1e-7, 'disp': False}
            )
            if res.success or res.fun < 0:
                v_opt = res.x
                c_opt = v_opt[:2*n].reshape((n, 2))
                r_opt = v_opt[2*n:]
                
                # Make strictly feasible by slight iterative shrinkage if needed
                r_opt = np.maximum(r_opt, 0.005)
                for _ in range(10):
                    # Check box
                    box_ok = np.all(c_opt[:, 0] - r_opt >= 0) and \
                             np.all(c_opt[:, 0] + r_opt <= 1) and \
                             np.all(c_opt[:, 1] - r_opt >= 0) and \
                             np.all(c_opt[:, 1] + r_opt <= 1)
                    # Check overlap
                    diff = c_opt[pair_i] - c_opt[pair_j]
                    dist = np.sqrt(np.sum(diff * diff, axis=1))
                    overlap_ok = np.all(dist >= r_opt[pair_i] + r_opt[pair_j] - 1e-12)

                    if box_ok and overlap_ok:
                        break
                    r_opt *= 0.997

                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        centers, radii = best_packing
    else:
        # Fallback grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)

    # Final robust verification and safety margin clamp
    for _ in range(20):
        valid = True
        for i in range(n):
            if centers[i, 0] - radii[i] < 0 or centers[i, 0] + radii[i] > 1 or \
               centers[i, 1] - radii[i] < 0 or centers[i, 1] + radii[i] > 1:
                valid = False
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-11:
                    valid = False
        if valid:
            break
        radii *= 0.999

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
