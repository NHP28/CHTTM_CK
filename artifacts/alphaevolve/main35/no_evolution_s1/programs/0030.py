"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(c, r, tol=1e-8):
        c = np.clip(c, r[:, None], 1.0 - r[:, None])
        for _ in range(30):
            changed = False
            for i in range(n):
                c[i, 0] = max(r[i], min(1.0 - r[i], c[i, 0]))
                c[i, 1] = max(r[i], min(1.0 - r[i], c[i, 1]))
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    req = r[i] + r[j]
                    if d < req:
                        if d < 1e-12:
                            diff = np.array([1.0, 0.0])
                        else:
                            diff = (c[j] - c[i]) / d
                        overlap = (req - d) * 0.51
                        c[i] -= diff * overlap
                        c[j] += diff * overlap
                        changed = True
            # Shrink radii if needed
            r = np.minimum(r, c[:, 0])
            r = np.minimum(r, 1.0 - c[:, 0])
            r = np.minimum(r, c[:, 1])
            r = np.minimum(r, 1.0 - c[:, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    if r[i] + r[j] > d:
                        excess = (r[i] + r[j] - d) / 2.0
                        r[i] = max(0.001, r[i] - excess)
                        r[j] = max(0.001, r[j] - excess)
            if not changed:
                break
        return c, r

    def get_initial_layouts():
        layouts = []
        
        # Layout 1: Hexagonal-ish grid with varied sizes (larger corners/edges)
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        c_list = []
        r_list = []
        for x in xs:
            for y in ys:
                if len(c_list) < n:
                    c_list.append([x, y])
                    # Larger near boundaries
                    dist_edge = min(x, 1-x, y, 1-y)
                    r_list.append(0.08 if dist_edge < 0.2 else 0.05)
        while len(c_list) < n:
            c_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            r_list.append(0.05)
        c = np.array(c_list[:n])
        r = np.array(r_list[:n])
        layouts.append(make_valid(c, r))

        # Layout 2: Concentric rings / spiral
        c_list = []
        r_list = []
        c_list.append([0.5, 0.5])
        r_list.append(0.1)
        for i in range(1, n):
            angle = i * 2.405
            rad = 0.08 + 0.35 * (i / n)
            x = 0.5 + rad * np.cos(angle)
            y = 0.5 + rad * np.sin(angle)
            c_list.append([x, y])
            r_list.append(0.04 + 0.03 * (1.0 - rad))
        c = np.array(c_list[:n])
        r = np.array(r_list[:n])
        layouts.append(make_valid(c, r))

        # Layout 3: Random restart
        for _ in range(3):
            c = np.random.uniform(0.15, 0.85, (n, 2))
            r = np.random.uniform(0.04, 0.1, n)
            layouts.append(make_valid(c, r))

        return layouts

    def objective(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def jacobian(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    def get_constraints():
        cons = []
        # Boundary constraints: c_i - r_i >= 0 => r_i <= c_i_x, etc.
        # i.e., c_i_x - r_i >= 0, 1 - c_i_x - r_i >= 0, etc.
        for i in range(n):
            def make_bnd_ineq(idx, dim, sign):
                # sign +1 means dim >= r_i (c_i - r >= 0), sign -1 means 1 - dim >= r_i (1 - c - r >= 0)
                if sign == 1:
                    return lambda x: x[2*i + dim] - x[2*n + i]
                else:
                    return lambda x: 1.0 - x[2*i + dim] - x[2*n + i]
            cons.append({'type': 'ineq', 'fun': make_bnd_ineq(i, 0, 1)})
            cons.append({'type': 'ineq', 'fun': make_bnd_ineq(i, 0, -1)})
            cons.append({'type': 'ineq', 'fun': make_bnd_ineq(i, 1, 1)})
            cons.append({'type': 'ineq', 'fun': make_bnd_ineq(i, 1, -1)})

        # Distance constraints: dist(c_i, c_j) >= r_i + r_j => dist^2 >= (r_i + r_j)^2
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_ineq(i, j):
                    return lambda x: (x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2 - (x[2*n+i] + x[2*n+j])**2
                cons.append({'type': 'ineq', 'fun': make_dist_ineq(i, j)})
        return cons

    constraints = get_constraints()
    
    best_packing = None
    best_score = -1.0

    layouts = get_initial_layouts()
    
    # We will loop through layouts and random perturbations while time permits
    iter_idx = 0
    while True:
        elapsed = time.perf_counter() - start_time
        time_left = time_budget - elapsed
        if time_left < 0.2:
            break

        if iter_idx < len(layouts):
            c, r = layouts[iter_idx]
        else:
            c = np.random.uniform(0.1, 0.9, (n, 2))
            r = np.full(n, 0.05)
            c, r = make_valid(c, r)
        iter_idx += 1

        x0 = np.concatenate([c.flatten(), r])
        
        # Bounds for variables: centers in [0, 1], radii in [0.001, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=jacobian,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape(n, 2)
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

        if iter_idx > 15 and time_left < 0.5:
            break

    if best_packing is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r_val = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r_val)
        best_packing = (centers, radii)

    # Final safety check & shrink to ensure strict validity
    c, r = best_packing
    c, r = make_valid(c, r)
    return c, r
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
