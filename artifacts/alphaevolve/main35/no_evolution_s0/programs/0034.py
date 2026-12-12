"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Iteratively push apart overlapping circles and enforce boundaries
        for _ in range(50):
            changed = False
            for i in range(n):
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                if radii[i] < 1e-6:
                    radii[i] = 1e-6
                
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        changed = True
                        if dist < 1e-8:
                            dir_vec = np.random.randn(2)
                            dir_vec /= np.linalg.norm(dir_vec)
                        else:
                            dir_vec = diff / dist
                        overlap = min_dist - dist
                        centers[i] += dir_vec * (overlap * 0.5)
                        centers[j] -= dir_vec * (overlap * 0.5)
                        
                        # Re-clip boundaries
                        centers[i] = np.clip(centers[i], radii[i], 1.0 - radii[i])
                        centers[j] = np.clip(centers[j], radii[j], 1.0 - radii[j])
            if not isinstance(centers, np.ndarray):
                break
        return centers, radii

    def generate_initial_layout():
        # Mix of different structures
        centers = []
        radii = []
        
        # Place some large circles in corners and edges
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(0.15)
            
        # Fill rest with a jittered grid or random positions
        while len(centers) < n:
            c = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
            r = np.random.uniform(0.04, 0.1)
            # check overlap with existing
            ok = True
            for existing_c, existing_r in zip(centers, radii):
                if np.linalg.norm(np.array(c) - np.array(existing_c)) < r + existing_r:
                    ok = False
                    break
            if ok or len(centers) > n - 5:
                centers.append(c)
                radii.append(r)
                
        return np.array(centers), np.array(radii)

    best_centers, best_radii = None, None
    best_score = -1.0

    # Try multiple optimization runs until time budget is nearly exhausted
    while time.perf_counter() - start_time < time_budget * 0.75:
        c_init, r_init = generate_initial_layout()
        x0 = np.concatenate([c_init.flatten(), r_init])

        # Optimization variables: x_0 ... x_{n-1}, y_0 ... y_{n-1}, r_0 ... r_{n-1}
        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        def constraint_bounds(x):
            # r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i, r_i > 0
            xs = x[:n]
            ys = x[n:2*n]
            rs = x[2*n:]
            res = []
            for i in range(n):
                res.append(xs[i] - rs[i])
                res.append(1.0 - rs[i] - xs[i])
                res.append(ys[i] - rs[i])
                res.append(1.0 - rs[i] - ys[i])
                res.append(rs[i] - 1e-4)
            return np.array(res)

        def constraint_overlap(x):
            xs = x[:n]
            ys = x[n:2*n]
            rs = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = (xs[i] - xs[j])**2 + (ys[i] - ys[j])**2
                    min_dist = rs[i] + rs[j]
                    res.append(dist_sq - min_dist**2)
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons, 
                           options={'maxiter': 100, 'ftol': 1e-4})
            if res.success or res.fun < 0:
                x_opt = res.x
                c_opt = np.column_stack((x_opt[:n], x_opt[n:2*n]))
                r_opt = x_opt[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                
                # Verify validity and score
                score = np.sum(r_opt)
                if score > best_score:
                    # Double check constraints strictly
                    valid = True
                    for i in range(n):
                        if r_opt[i] <= 0 or c_opt[i, 0] < r_opt[i] - 1e-9 or c_opt[i, 0] > 1.0 - r_opt[i] + 1e-9 or \
                           c_opt[i, 1] < r_opt[i] - 1e-9 or c_opt[i, 1] > 1.0 - r_opt[i] + 1e-9:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(c_opt[i] - c_opt[j]) < r_opt[i] + r_opt[j] - 1e-9:
                                valid = False
                    if valid and score > best_score:
                        best_score = score
                        best_centers = c_opt.copy()
                        best_radii = r_opt.copy()
        except Exception:
            pass

    if best_centers is None:
        # Fallback to simple grid if optimization fails
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safety shrink to guarantee 1e-9 validity tolerance
    best_radii *= 0.999999
    best_centers, best_radii = make_valid(best_centers, best_radii)
    
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
