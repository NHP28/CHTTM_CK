"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(30):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if d < req:
                        if d < 1e-12:
                            dir_v = np.array([1.0, 0.0])
                        else:
                            dir_v = (centers[j] - centers[i]) / d
                        excess = req - d
                        centers[i] -= 0.5 * excess * dir_v
                        centers[j] += 0.5 * excess * dir_v
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        return centers, radii

    def refine(init_centers, init_radii):
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        def obj(x):
            return -np.sum(x[2*n:])

        def jac(x):
            j = np.zeros(3 * n)
            j[2*n:] = -1.0
            return j

        cons = []
        # Boundaries
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - x[i]}) # x_i >= r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: (1.0 - x[2*n+i]) - x[i]}) # x_i <= 1 - r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - x[n+i]}) # y_i >= r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: (1.0 - x[2*n+i]) - x[n+i]}) # y_i <= 1 - r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - 1e-4}) # r_i >= 1e-4

        # Pairwise distance
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n+i] - x[n+j]
                    return np.sqrt(dx*dx + dy*dy + 1e-16) - (x[2*n+i] + x[2*n+j])
                cons.append({'type': 'ineq', 'fun': dist_ineq})

        res = scipy.optimize.minimize(obj, x0, method='SLSQP', jac=jac, constraints=cons,
                                      options={'maxiter': 150, 'ftol': 1e-6})
        if res.success or res.fun < -0.1:
            c = res.x[:2*n].reshape((n, 2))
            r = res.x[2*n:]
        else:
            c = init_centers
            r = init_radii
        return make_valid(c, r)

    candidates = []
    
    # Candidate 1: Hexagonal grid
    rows = int(np.ceil(np.sqrt(n)))
    cols = int(np.ceil(n / rows))
    dy = 1.0 / (rows + 1)
    dx = 1.0 / (cols + 1)
    r_base = min(dx, dy) * 0.45
    c_list = []
    for i in range(rows):
        for j in range(cols):
            if len(c_list) < n:
                offset = 0.5 * dx if i % 2 == 1 else 0.0
                c_list.append([(j + 1) * dx + offset, (i + 1) * dy])
    c_arr = np.array(c_list[:n])
    r_arr = np.full(n, r_base)
    candidates.append(refine(c_arr, r_arr))

    # Candidate 2: Random perturbed with varied radii
    np.random.seed(42)
    for _ in range(3):
        c_rand = np.random.uniform(0.2, 0.8, size=(n, 2))
        r_rand = np.random.uniform(0.05, 0.15, size=n)
        candidates.append(refine(c_rand, r_rand))

    best_centers, best_radii = None, None
    best_score = -1.0

    for c, r in candidates:
        # Strict final validation and radius shrink
        for i in range(n):
            r[i] = min(r[i], c[i,0], 1-c[i,0], c[i,1], 1-c[i,1])
        c, r = make_valid(c, r)
        
        # Shrink slightly to ensure strict inequality
        r *= 0.999
        score = np.sum(r)
        if score > best_score:
            best_score = score
            best_centers, best_radii = c, r

    # If time permits, run more local optimizations
    while time.perf_counter() - start_time < time_budget * 0.7:
        c_pert = best_centers + np.random.normal(0, 0.02, size=best_centers.shape)
        r_pert = best_radii * np.random.uniform(0.9, 1.1, size=n)
        c_pert, r_pert = make_valid(c_pert, r_pert)
        c_new, r_new = refine(c_pert, r_pert)
        for i in range(n):
            r_new[i] = min(r_new[i], c_new[i,0], 1-c_new[i,0], c_new[i,1], 1-c_new[i,1])
        c_new, r_new = make_valid(c_new, r_new)
        r_new *= 0.999
        score = np.sum(r_new)
        if score > best_score:
            best_score = score
            best_centers, best_radii = c_new, r_new

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
