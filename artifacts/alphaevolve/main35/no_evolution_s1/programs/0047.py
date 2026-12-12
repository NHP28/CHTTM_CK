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
                r_i = radii[i]
                cx, cy = centers[i]
                if cx < r_i: centers[i, 0] = r_i; changed = True
                if cx > 1 - r_i: centers[i, 0] = 1 - r_i; changed = True
                if cy < r_i: centers[i, 1] = r_i; changed = True
                if cy > 1 - r_i: centers[i, 1] = 1 - r_i; changed = True
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if d < req:
                        if d < 1e-12:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        excess = req - d
                        centers[i] -= dir_vec * (excess * 0.5)
                        centers[j] += dir_vec * (excess * 0.5)
                        changed = True
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not changed:
                break
        
        # Shrink radii so no overlaps exist
        for _ in range(30):
            max_viol = 0.0
            for i in range(n):
                r = radii[i]
                max_viol = max(max_viol, r - centers[i, 0], r - (1 - centers[i, 0]), r - centers[i, 1], r - (1 - centers[i, 1]))
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if sum_r > d:
                        max_viol = max(max_viol, sum_r - d)
            if max_viol < 1e-12:
                break
            radii *= 0.999
        return centers, radii

    def get_initial_layouts():
        layouts = []
        
        # 1. Hexagonal-ish grid
        xs = np.linspace(0.1, 0.9, 5)
        ys = np.linspace(0.1, 0.9, 6)
        xx, yy = np.meshgrid(xs, ys)
        pts = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        if len(pts) < n:
            pts = np.vstack([pts, np.random.rand(n - len(pts), 2) * 0.8 + 0.1])
        radii = np.full(n, 0.08)
        layouts.append((pts, radii))
        
        # 2. Corner and edge biased layout
        pts = []
        # 4 corners
        pts.append([0.1, 0.1])
        pts.append([0.9, 0.1])
        pts.append([0.1, 0.9])
        pts.append([0.9, 0.9])
        # 4 edges
        pts.append([0.5, 0.08])
        pts.append([0.5, 0.92])
        pts.append([0.08, 0.5])
        pts.append([0.92, 0.5])
        # interior random
        while len(pts) < n:
            pts.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        pts = np.array(pts[:n])
        radii = np.full(n, 0.08)
        layouts.append((pts, radii))
        
        # 3. Concentric rings + center
        pts = [[0.5, 0.5]]
        for r_ring in [0.2, 0.4]:
            num_ring = 8
            for k in range(num_ring):
                angle = 2 * np.pi * k / num_ring
                pts.append([0.5 + r_ring * np.cos(angle), 0.5 + r_ring * np.sin(angle)])
        while len(pts) < n:
            pts.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        pts = np.array(pts[:n])
        radii = np.full(n, 0.07)
        layouts.append((pts, radii))

        return layouts

    best_score = -1.0
    best_packing = (None, None)

    layouts = get_initial_layouts()
    
    # Add random perturbations
    extra_layouts = []
    for pts, rads in layouts:
        for _ in range(3):
            p_pert = pts + np.random.normal(0, 0.03, pts.shape)
            r_pert = rads + np.random.uniform(-0.01, 0.01, rads.shape)
            r_pert = np.clip(r_pert, 0.01, 0.25)
            extra_layouts.append((p_pert, r_pert))
    layouts.extend(extra_layouts)

    for pts, rads in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        pts, rads = make_valid(pts, rads)
        
        # SLSQP optimization
        x0 = np.hstack([pts.ravel(), rads])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def grad_objective(x):
            g = np.zeros_like(x)
            g[2*n:] = -1.0
            return g

        cons = []
        # Box constraints and containment
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n + i],
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*i else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n + i],
                         'jac': lambda x, i=i: np.array([-1.0 if k == 2*i else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n + i],
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*i+1 else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n + i],
                         'jac': lambda x, i=i: np.array([-1.0 if k == 2*i+1 else (-1.0 if k == 2*n+i else 0.0) for k in range(3*n)])})
            # r_i >= 0.01
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.01,
                         'jac': lambda x, i=i: np.array([1.0 if k == 2*n+i else 0.0 for k in range(3*n)])})

        # Distance constraints between pairs
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n+i] + x[2*n+j])
                def dist_jac(x, i=i, j=j):
                    g = np.zeros(3*n)
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    d = np.sqrt(dx*dx + dy*dy)
                    if d < 1e-12:
                        d = 1e-12
                    g[2*i] = dx / d
                    g[2*i+1] = dy / d
                    g[2*j] = -dx / d
                    g[2*j+1] = -dy / d
                    g[2*n+i] = -1.0
                    g[2*n+j] = -1.0
                    return g
                cons.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        for i in range(n):
            bounds.append((0.01, 0.5))

        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', jac=grad_objective, constraints=cons,
                bounds=bounds, options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.status in [0, 9]:
                opt_x = res.x[:2*n].reshape((n, 2))
                opt_r = res.x[2*n:]
                opt_x, opt_r = make_valid(opt_x, opt_r)
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_packing = (opt_x.copy(), opt_r.copy())
        except Exception:
            pass

    if best_packing[0] is None:
        # Fallback to simple valid grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
