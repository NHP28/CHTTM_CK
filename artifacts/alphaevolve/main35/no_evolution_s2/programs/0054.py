"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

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
                        centers[i] = np.clip(centers[i], radii[i], 1.0 - radii[i])
                        centers[j] = np.clip(centers[j], radii[j], 1.0 - radii[j])
                        changed = True
            for i in range(n):
                centers[i] = np.clip(centers[i], radii[i], 1.0 - radii[i])
            if not changed:
                break
        
        for _ in range(50):
            max_viol = 0.0
            for i in range(n):
                r = radii[i]
                max_viol = max(max_viol, r - centers[i, 0], r - centers[i, 1], centers[i, 0] + r - 1.0, centers[i, 1] + r - 1.0)
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    max_viol = max(max_viol, radii[i] + radii[j] - d)
            if max_viol <= 1e-12:
                break
            radii -= max_viol * 1.1 / n
            radii = np.maximum(radii, 1e-5)
            
        return centers, radii

    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Grid with variable sizes
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.15, 0.85, k)
        ys = np.linspace(0.15, 0.85, k)
        c = []
        for x in xs:
            for y in ys:
                c.append([x, y])
        centers = np.array(c[:n])
        radii = np.random.uniform(0.04, 0.08, n)
        layouts.append((centers, radii))
        
        # Layout 2: Hexagonal-ish
        c = []
        row = 0
        y = 0.1
        while len(c) < n:
            x_offset = 0.05 if row % 2 == 1 else 0.15
            x = x_offset
            while x < 0.9 and len(c) < n:
                c.append([x, y])
                x += 0.18
            y += 0.16
            row += 1
            if y > 0.9:
                break
        while len(c) < n:
            c.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        centers = np.array(c[:n])
        radii = np.full(n, 0.06)
        layouts.append((centers, radii))
        
        # Layout 3: Corners large, center small
        c = []
        r_vals = []
        # corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for pt in corners:
            if len(c) < n:
                c.append(pt)
                r_vals.append(0.12)
        while len(c) < n:
            c.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            r_vals.append(0.04)
        layouts.append((np.array(c), np.array(r_vals)))
        
        return layouts

    best_score = -1.0
    best_centers = None
    best_radii = None

    layouts = generate_initial_layouts(n)
    
    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        init_c, init_r = make_valid(init_c, init_r)
        
        x0 = np.concatenate([init_c.flatten(), init_r])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        cons = []
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        for i in range(n):
            def make_bnd_func(idx, dim, sign):
                # sign +1: coord - r >= 0 -> coord - r
                # sign -1: 1 - coord - r >= 0 -> 1 - coord - r
                if sign == 1:
                    return lambda x: x[idx] - x[2*n + i]
                else:
                    return lambda x: 1.0 - x[idx] - x[2*n + i]
            
            # x - r >= 0
            cons.append({'type': 'ineq', 'fun': make_bnd_func(2*i, 0, 1)})
            # 1 - x - r >= 0
            cons.append({'type': 'ineq', 'fun': make_bnd_func(2*i, 0, -1)})
            # y - r >= 0
            cons.append({'type': 'ineq', 'fun': make_bnd_func(2*i+1, 1, 1)})
            # 1 - y - r >= 0
            cons.append({'type': 'ineq', 'fun': make_bnd_func(2*i+1, 1, -1)})
            
        # Distance constraints: dist(i, j) - r_i - r_j >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_func(ii, jj):
                    return lambda x: np.sqrt((x[2*ii] - x[2*jj])**2 + (x[2*ii+1] - x[2*jj+1])**2) - x[2*n + ii] - x[2*n + jj]
                cons.append({'type': 'ineq', 'fun': make_dist_func(i, j)})

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=cons, bounds=bounds,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.99)

    # Final validity enforcement with safety margin
    best_centers, best_radii = make_valid(best_centers, best_radii)
    best_radii *= 0.999999
    
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
