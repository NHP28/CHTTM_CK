"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Corner/edge heavy + interior
        np.random.seed(42)
        c = []
        r = []
        # Place 4 corners
        corner_r = 0.12
        for x, y in [(corner_r, corner_r), (1-corner_r, corner_r), (corner_r, 1-corner_r), (1-corner_r, 1-corner_r)]:
            c.append([x, y])
            r.append(corner_r)
        # Place some edge circles
        edge_r = 0.09
        for x, y in [(0.5, edge_r), (edge_r, 0.5), (1-edge_r, 0.5), (0.5, 1-edge_r)]:
            c.append([x, y])
            r.append(edge_r)
        # Fill remaining with smaller circles
        rem = n - len(c)
        for i in range(rem):
            x = np.random.uniform(0.2, 0.8)
            y = np.random.uniform(0.2, 0.8)
            c.append([x, y])
            r.append(0.06)
        layouts.append((np.array(c), np.array(r)))
        
        # Layout 2: Hexagonal-ish grid with variable radii
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        c2 = []
        r2 = []
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                if len(c2) < n:
                    c2.append([x, y])
                    # larger near center, smaller near edges
                    dist_center = np.hypot(x - 0.5, y - 0.5)
                    rad = max(0.05, 0.12 - 0.1 * dist_center)
                    r2.append(rad)
        layouts.append((np.array(c2)[:n], np.array(r2)[:n]))
        
        # Layout 3: Random valid small packing
        c3 = []
        r3 = []
        for _ in range(n):
            c3.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            r3.append(0.05)
        layouts.append((np.array(c3), np.array(r3)))
        
        return layouts

    def enforce_validity(centers, radii):
        # Scale back and shift to ensure strict containment and non-overlap
        n = len(radii)
        # Ensure inside box
        for i in range(n):
            radii[i] = max(0.001, radii[i])
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            
        # Ensure no overlap by scaling down radii iteratively if needed
        for _ in range(5):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        factor = d / min_d * 0.999
                        radii[i] *= factor
                        radii[j] *= factor
                        changed =True
                # Box check
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            if not changed:
                break
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Time allocation per layout
    time_per_layout = max(0.2, (time_budget - 0.5) / max(1, len(layouts)))

    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget - 0.2:
            break
            
        x0 = np.concatenate([init_c.flatten(), init_r])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if k == i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i],
                                'jac': lambda x, i=i: np.array([-1.0 if k == n + i else (-1.0 if k == 2*n + i else 0.0) for k in range(3*n)])})
            # r_i >= 0.01
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.01,
                                'jac': lambda x, i=i: np.array([1.0 if k == 2*n + i else 0.0 for k in range(3*n)])})

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    return np.hypot(dx, dy) - (x[2*n + i] + x[2*n + j])
                
                def dist_jac(x, i=i, j=j):
                    g = np.zeros(3*n)
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    d = np.hypot(dx, dy)
                    if d > 1e-12:
                        g[i] = dx / d
                        g[j] = -dx / d
                        g[n + i] = dy / d
                        g[n + j] = -dy / d
                    g[2*n + i] = -1.0
                    g[2*n + j] = -1.0
                    return g

                constraints.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})

        bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            
            if res.success or res.status in [3, 4]: # 3/4 are iteration limit reached, often still valid/good
                cand_c = res.x[:2*n].reshape((n, 2))
                cand_r = res.x[2*n:]
                cand_c, cand_r = enforce_validity(cand_c, cand_r)
                score = np.sum(cand_r)
                if score > best_score:
                    best_score = score
                    best_centers = cand_c
                    best_radii = cand_r
        except Exception:
            pass

    if best_centers is None:
        # Fallback to initial simple grid if optimization fails completely
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r) * 0.99

    best_centers, best_radii = enforce_validity(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
