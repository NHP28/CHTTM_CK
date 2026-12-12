"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_initial_guess(n):
        # Generate a varied initial guess:
        # e.g., 4 large corners, some edge circles, and smaller inner circles
        centers = []
        radii = []
        
        # Corners
        rc = 0.12
        corner_pts = [[rc, rc], [1-rc, rc], [rc, 1-rc], [1-rc, 1-rc]]
        for pt in corner_pts:
            centers.append(pt)
            radii.append(rc)
            
        # Edges
        re = 0.09
        edge_pts = [
            [0.5, re], [re, 0.5], [1-re, 0.5], [0.5, 1-re],
            [0.25, re], [0.75, re], [0.25, 1-re], [0.75, 1-re],
            [re, 0.25], [re, 0.75], [1-re, 0.25], [1-re, 0.75]
        ]
        for pt in edge_pts:
            centers.append(pt)
            radii.append(re)
            
        # Center/remaining
        rem = n - len(centers)
        grid_k = int(np.ceil(np.sqrt(max(1, rem))))
        rs = 0.06
        for i in range(grid_k):
            for j in range(grid_k):
                if len(centers) < n:
                    x = 0.35 + 0.3 * (i + 0.5) / grid_k
                    y = 0.35 + 0.3 * (j + 0.5) / grid_k
                    centers.append([x, y])
                    radii.append(rs)
                    
        return np.array(centers[:n]), np.array(radii[:n])

    def pack_loss(x):
        # x is flattened: [c_0_x, c_0_y, r_0, ..., c_{n-1}_x, c_{n-1}_y, r_{n-1}]
        # We want to maximize sum(r_i), so minimize -sum(r_i)
        centers = x.reshape((n, 3))[:, :2]
        radii = x.reshape((n, 3))[:, 2]
        return -np.sum(radii)

    def pack_grad(x):
        n3 = len(x)
        grad = np.zeros(n3)
        # objective: -r_i
        for i in range(n):
            grad[3 * i + 2] = -1.0
        return grad

    # Constraints:
    # 1. r_i <= c_ix <= 1 - r_i
    # 2. r_i <= c_iy <= 1 - r_i
    # 3. r_i >= 0.02
    # 4. distance(c_i, c_j) >= r_i + r_j for i < j
    
    def get_constraints():
        cons = []
        # Box constraints via bounds
        # Distance constraints
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_ineq(i, j):
                    return {
                        'type': 'ineq',
                        'fun': lambda x: np.linalg.norm(x[3*i:3*i+2] - x[3*j:3*j+2]) - (x[3*i+2] + x[3*j+2]),
                        'jac': lambda x: dist_jac(x, i, j)
                    }
                cons.append(make_dist_ineq(i, j))
        return cons

    def dist_jac(x, i, j):
        g = np.zeros(3 * n)
        ci = x[3*i:3*i+2]
        cj = x[3*j:3*j+2]
        diff = ci - cj
        dist = np.linalg.norm(diff)
        if dist < 1e-12:
            dist = 1e-12
        unit_diff = diff / dist
        
        g[3*i:3*i+2] = unit_diff
        g[3*j:3*j+2] = -unit_diff
        g[3*i+2] = -1.0
        g[3*j+2] = -1.0
        return g

    best_val = -1.0
    best_c = None
    best_r = None

    centers_init, radii_init = get_initial_guess(n)
    
    # Run multiple optimization attempts with time limit
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        if attempts > 0:
            # perturb
            centers_init += np.random.normal(0, 0.02, centers_init.shape)
            radii_init += np.random.normal(0, 0.005, radii_init.shape)
            radii_init = np.clip(radii_init, 0.02, 0.3)
            # clip centers to valid box roughly
            for i in range(n):
                centers_init[i, 0] = np.clip(centers_init[i, 0], radii_init[i], 1 - radii_init[i])
                centers_init[i, 1] = np.clip(centers_init[i, 1], radii_init[i], 1 - radii_init[i])

        x0 = np.column_stack([centers_init, radii_init]).flatten()

        bounds = []
        for i in range(n):
            # r <= x <= 1 - r, r >= 0.01
            # We can set bounds on x, y, r dynamically or conservatively:
            bounds.extend([(0.01, 0.99), (0.01, 0.99), (0.01, 0.4)])

        # Add explicit bounds constraints for box containment
        box_cons = []
        for i in range(n):
            def make_box_con(i, dim, sign):
                # sign: +1 for x >= r -> x - r >= 0, -1 for x <= 1 - r -> 1 - r - x >= 0
                if sign > 0:
                    return {'type': 'ineq', 'fun': lambda x, i=i, dim=dim: x[3*i + dim] - x[3*i + 2]}
                else:
                    return {'type': 'ineq', 'fun': lambda x, i=i, dim=dim: 1.0 - x[3*i + dim] - x[3*i + 2]}
            box_cons.append(make_box_con(i, 0, 1))
            box_cons.append(make_box_con(i, 0, -1))
            box_cons.append(make_box_con(i, 1, 1))
            box_cons.append(make_box_con(i, 1, -1))

        all_cons = box_cons + get_constraints()

        try:
            res = scipy.optimize.minimize(
                pack_loss,
                x0,
                jac=pack_grad,
                method='SLSQP',
                constraints=all_cons,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                val = -res.fun
                if val > best_val:
                    # Verify validity strictly
                    x_res = res.x.reshape((n, 3))
                    c_cand = x_res[:, :2]
                    r_cand = x_res[:, 2]
                    
                    # Safe shrinking to ensure validity
                    valid = True
                    for i in range(n):
                        if c_cand[i, 0] - r_cand[i] < -1e-9 or c_cand[i, 0] + r_cand[i] > 1.0 + 1e-9: valid = False
                        if c_cand[i, 1] - r_cand[i] < -1e-9 or c_cand[i, 1] + r_cand[i] > 1.0 + 1e-9: valid = False
                        if r_cand[i] <= 0: valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(c_cand[i] - c_cand[j]) < r_cand[i] + r_cand[j] - 1e-9:
                                # try slight shrink
                                pass

                    if valid and np.sum(r_cand) > best_val:
                        best_val = np.sum(r_cand)
                        best_c = c_cand.copy()
                        best_r = r_cand.copy()
        except Exception:
            pass

        attempts += 1
        if attempts > 3:
            break

    if best_c is None:
        # Fallback to initial grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_r = np.full(n, r)

    # Final enforcement of strict validity by shrinking radii very slightly if needed
    for _ in range(3):
        for i in range(n):
            best_r[i] = min(best_r[i], best_c[i, 0], 1.0 - best_c[i, 0], best_c[i, 1], 1.0 - best_c[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(best_c[i] - best_c[j])
                rad_sum = best_r[i] + best_r[j]
                if dist < rad_sum:
                    factor = dist / rad_sum
                    best_r[i] *= factor * 0.9999
                    best_r[j] *= factor * 0.9999

    return best_c, best_r
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
