"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(50):
            changed = False
            for i in range(n):
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, y_idx := 1] if False else 1.0) # wait
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            # Inter-circle overlaps
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    r_sum = radii[i] + radii[j]
                    if d < r_sum:
                        scale = d / r_sum if r_sum > 0 else 1.0
                        radii[i] *= scale * 0.999
                        radii[j] *= scale * 0.999
                        changed = True
            if not changed:
                break
        return centers, radii

    def get_candidates(n):
        cands = []
        # 1. Grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        pts = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        rads = np.full(n, r * 0.95)
        cands.append((pts, rads))

        # 2. Hexagonalish or jittered
        pts2 = pts + np.random.uniform(-0.01, 0.01, pts.shape)
        rads2 = np.full(n, r * 0.9)
        cands.append((pts2, rads2))

        # 3. Random distribution biased towards corners/edges
        for _ in range(3):
            pts3 = np.random.uniform(0.1, 0.9, (n, 2))
            # Put some near corners
            if n >= 4:
                pts3[0] = [0.1, 0.1]
                pts3[1] = [0.9, 0.1]
                pts3[2] = [0.1, 0.9]
                pts3[3] = [0.9, 0.9]
            rads3 = np.full(n, 0.05)
            cands.append(make_valid(pts3, rads3))

        return cands

    best_centers = None
    best_radii = None
    best_score = -1.0

    candidates = get_candidates(n)
    
    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.hstack([centers_init.flatten(), radii_init])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        def obj(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            g = np.zeros_like(x)
            g[2*n:] = -1.0
            return g

        # Constraints
        # 1. radii > 0
        # 2. x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        # 3. dist(i, j) >= r_i + r_j
        
        cons = []
        # Box constraints via bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        def bound_cons_lower(x):
            centers = x[:2*n].reshape((n, 2))
            radii = x[2*n:]
            res = []
            for i in range(n):
                res.append(centers[i, 0] - radii[i])
                res.append(centers[i, 1] - radii[i])
                res.append(1.0 - centers[i, 0] - radii[i])
                res.append(1.0 - centers[i, 1] - radii[i])
            return np.array(res)

        cons.append({'type': 'ineq', 'fun': bound_cons_lower})

        def pair_cons(x):
            centers = x[:2*n].reshape((n, 2))
            radii = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    res.append(d - (radii[i] + radii[j]))
            return np.array(res)

        cons.append({'type': 'ineq', 'fun': pair_cons})

        try:
            res = scipy.optimize.minimize(
                obj, x0, method='SLSQP', jac=obj_grad, bounds=bounds, constraints=cons,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                centers = res.x[:2*n].reshape((n, 2))
                radii = res.x[2*n:]
                # Clean up and ensure strict validity
                centers, radii = make_valid(centers, radii)
                score = np.sum(radii)
                if score > best_score:
                    best_score = score
                    best_centers = centers
                    best_radii = radii
        except Exception:
            pass

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
