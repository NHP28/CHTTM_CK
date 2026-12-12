"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_valid_packing(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        n_c = len(radii)
        for _ in range(30):
            changed = False
            for i in range(n_c):
                for j in range(i + 1, n_c):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        changed = True
                        if dist > 1e-12:
                            overlap = min_dist - dist
                            dir_vec = (centers[j] - centers[i]) / dist
                            shift = overlap * 0.51
                            centers[i] -= dir_vec * shift
                            centers[j] += dir_vec * shift
                        else:
                            centers[j] += np.array([1e-5, 1e-5])
                # Box constraints
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            if not changed:
                break
        
        # Shrink to strictly valid
        for _ in range(50):
            valid = True
            for i in range(n_c):
                if centers[i, 0] - radii[i] < -1e-12 or centers[i, 0] + radii[i] > 1.0 + 1e-12:
                    valid = False
                if centers[i, 1] - radii[i] < -1e-12 or centers[i, 1] + radii[i] > 1.0 + 1e-12:
                    valid = False
                for j in range(i + 1, n_c):
                    if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-12:
                        valid = False
            if valid:
                break
            radii *= 0.999
        
        # Final clip and clamp
        centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
        centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
        return centers, radii

    def objective(x):
        return -np.sum(x[2*n:])

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        cons = []
        # Box constraints: r <= cx <= 1-r, r <= cy <= 1-r
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 0])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 1])
            cons.append(radii[i] - 1e-4) # min radius
        # Distance constraints: dist(i, j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
        return np.array(cons)

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Generate candidate initial layouts
    layouts = []
    
    # 1. Grid with varying sizes
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / (k + 0.5)
    c_list = []
    r_list = []
    for i in range(k):
        for j in range(k):
            if len(c_list) < n:
                c_list.append([(2 * i + 1) * r_base, (2 * j + 1) * r_base])
                # Larger in corners/edges
                if (i == 0 or i == k-1) and (j == 0 or j == k-1):
                    r_list.append(r_base * 1.3)
                elif i == 0 or i == k-1 or j == 0 or j == k-1:
                    r_list.append(r_base * 1.1)
                else:
                    r_list.append(r_base * 0.9)
    layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))

    # 2. Concentric / Ring layout + center
    c_list = [[0.5, 0.5]]
    r_list = [0.22]
    num_ring = n - 1
    for i in range(num_ring):
        angle = 2 * np.pi * i / num_ring
        dist = 0.35
        c_list.append([0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)])
        r_list.append(0.12)
    layouts.append((np.array(c_list[:n]), np.array(r_list[:n])))

    # 3. Random perturbed layout
    np.random.seed(42)
    c_rand = np.random.uniform(0.2, 0.8, (n, 2))
    r_rand = np.full(n, 0.1)
    layouts.append((c_rand, r_rand))

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        
        # Ensure initial is valid
        centers_init, radii_init = get_valid_packing(centers_init, radii_init)
        
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Run SLSQP optimization
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = get_valid_packing(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            score = np.sum(radii_init)
            if score > best_score:
                best_score = score
                best_centers = centers_init
                best_radii = radii_init

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
