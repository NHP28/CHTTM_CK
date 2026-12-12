"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_time_left():
        return time_budget - (time.perf_counter() - start_time)

    # Helper to check validity and clamp / repair
    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Iteratively push apart overlapping circles slightly
        for _ in range(5):
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d > 1e-8:
                            diff = (min_d - d) / d
                            shift = 0.5 * diff * (centers[j] - centers[i])
                            centers[i] -= shift
                            centers[j] += shift
                        else:
                            centers[i] += np.array([1e-5, 0.0])
                            centers[j] -= np.array([1e-5, 0.0])
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        return centers, radii

    def optimize_layout(init_centers, init_radii):
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((init_radii[i] * 0.1, 1.0 - init_radii[i] * 0.1)) # x
        for i in range(n):
            bounds.append((init_radii[i] * 0.1, 1.0 - init_radii[i] * 0.1)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        # Constraints
        # 1. Containment: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        # 2. Non-overlap: dist(i, j) >= r_i + r_j
        
        def constraint_fun(x):
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            
            # Containment constraints (4n)
            cons = []
            cons.append(c[:, 0] - r)
            cons.append(1.0 - c[:, 0] - r)
            cons.append(c[:, 1] - r)
            cons.append(1.0 - c[:, 1] - r)
            
            # Non-overlap constraints (n*(n-1)/2)
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    cons.append(np.array([dist - (r[i] + r[j])]))
                    
            return np.concatenate([np.atleast_1d(val) for val in cons])

        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        # We use SLSQP
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints={'type': 'ineq', 'fun': constraint_fun},
            options={'maxiter': 150, 'ftol': 1e-6}
        )

        if res.success or res.fun < 0:
            opt_c = res.x[:2*n].reshape((n, 2))
            opt_r = res.x[2*n:]
            # Ensure strict validity by shrinking radii slightly
            opt_c, opt_r = make_valid(opt_c, opt_r)
            # Final tiny shrink for safety
            opt_r *= 0.9999
            opt_c = np.clip(opt_c, opt_r[:, None], 1.0 - opt_r[:, None])
            return opt_c, opt_r, -res.fun
        else:
            return init_centers, init_radii, np.sum(init_radii)

    # Generate diverse initial candidates
    candidates = []

    # Candidate 1: Hexagonal-ish grid with varied radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    centers_list = []
    radii_list = []
    for i in range(k):
        for j in range(k):
            if len(centers_list) < n:
                offset = 0.5 * r_base if i % 2 == 1 else 0.0
                x = np.clip((2 * j + 1) * r_base + offset, r_base, 1 - r_base)
                y = np.clip((2 * i + 1) * r_base * 0.866, r_base, 1 - r_base)
                centers_list.append([x, y])
                # Make some corners/edges larger
                if (i == 0 or i == k-1) and (j == 0 or j == k-1):
                    radii_list.append(r_base * 1.3)
                else:
                    radii_list.append(r_base * 0.9)
    candidates.append((np.array(centers_list[:n]), np.array(radii_list[:n])))

    # Candidate 2: Concentric rings / layers
    centers_list = []
    radii_list = []
    # Center circle
    centers_list.append([0.5, 0.5])
    radii_list.append(0.18)
    # Ring 1
    num_ring1 = min(6, n - len(centers_list))
    for i in range(num_ring1):
        angle = 2 * np.pi * i / num_ring1
        r_dist = 0.28
        centers_list.append([0.5 + r_dist * np.cos(angle), 0.5 + r_dist * np.sin(angle)])
        radii_list.append(0.12)
    # Ring 2 / filling
    while len(centers_list) < n:
        angle = 2 * np.pi * len(centers_list) / (n - len(centers_list) + 6)
        r_dist = 0.42
        x = np.clip(0.5 + r_dist * np.cos(angle), 0.1, 0.9)
        y = np.clip(0.5 + r_dist * np.sin(angle), 0.1, 0.9)
        centers_list.append([x, y])
        radii_list.append(0.08)
    candidates.append((np.array(centers_list[:n]), np.array(radii_list[:n])))

    # Candidate 3: Random perturbed layout
    np.random.seed(42)
    rc3 = np.random.uniform(0.1, 0.9, (n, 2))
    rr3 = np.full(n, 0.08)
    candidates.append((rc3, rr3))

    best_score = -1.0
    best_packing = None

    for init_c, init_r in candidates:
        if get_time_left() < 0.2:
            break
        try:
            c_opt, r_opt, score = optimize_layout(init_c, init_r)
            if score > best_score:
                best_score = score
                best_packing = (c_opt, r_opt)
        except Exception:
            pass

    # If optimization failed, fallback to a safe grid
    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.95)
        best_packing = (centers, radii)

    # Multi-start loop if time permits, perturbing the best so far
    while get_time_left() > 0.4:
        try:
            c_cur, r_cur = best_packing
            # Perturb
            np.random.seed()
            c_pert = c_cur + np.random.normal(0, 0.02, c_cur.shape)
            r_pert = r_cur * np.random.uniform(0.95, 1.05, r_cur.shape)
            c_pert, r_pert = make_valid(c_pert, r_pert)
            
            c_opt, r_opt, score = optimize_layout(c_pert, r_pert)
            if score > best_score:
                best_score = score
                best_packing = (c_opt, r_opt)
        except Exception:
            break

    final_c, final_r = best_packing
    # Final strict safety check
    final_c, final_r = make_valid(final_c, final_r)
    final_r *= 0.99995
    final_c = np.clip(final_c, final_r[:, None], 1.0 - final_r[:, None])

    return final_c, final_r
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
