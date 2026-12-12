"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def time_left():
        return time_budget - (time.perf_counter() - start_time)

    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-ish staggered rows
        cols = 5
        rows = int(np.ceil(n / cols))
        centers = []
        for i in range(rows):
            for j in range(cols):
                if len(centers) >= n:
                    break
                x = (j + 0.5 + (0.5 if i % 2 == 1 else 0)) / (cols + 0.5)
                y = (i + 0.5) / rows
                x = np.clip(x, 0.1, 0.9)
                y = np.clip(y, 0.1, 0.9)
                centers.append([x, y])
        centers = np.array(centers[:n])
        radii = np.full(n, 0.04)
        layouts.append((centers, radii))

        # Layout 2: Corner/edge heavy with some center circles
        centers = []
        # 4 corners
        centers.append([0.15, 0.15])
        centers.append([0.85, 0.15])
        centers.append([0.15, 0.85])
        centers.append([0.85, 0.85])
        # 4 edges
        centers.append([0.5, 0.12])
        centers.append([0.5, 0.88])
        centers.append([0.12, 0.5])
        centers.append([0.88, 0.5])
        # Interior grid for the rest
        rem = n - len(centers)
        grid_k = int(np.ceil(np.sqrt(rem)))
        for i in range(grid_k):
            for j in range(grid_k):
                if len(centers) >= n:
                    break
                x = 0.3 + 0.4 * (i + 0.5) / grid_k
                y = 0.3 + 0.4 * (j + 0.5) / grid_k
                centers.append([x, y])
        centers = np.array(centers[:n])
        radii = np.full(n, 0.04)
        layouts.append((centers, radii))

        # Layout 3: Random valid-ish
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.full(n, 0.03)
        layouts.append((centers, radii))

        return layouts

    def enforce_validity(centers, radii):
        # Clip centers so r <= x <= 1-r, r <= y <= 1-r
        for _ in range(3):
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
            
            # Resolve overlaps
            for i in range(n):
                for j in range(i + 1, n):
                    dvec = centers[i] - centers[j]
                    dist = np.linalg.norm(dvec)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        if dist < 1e-8:
                            dvec = np.random.uniform(-1, 1, size=2)
                            dist = np.linalg.norm(dvec)
                        push = (min_dist - dist) / 2.0
                        unit = dvec / dist
                        centers[i] += unit * push
                        centers[j] -= unit * push
        # Final clip and radius reduction
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
            radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])

        # Pairwise overlap final check & shrink
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                sum_r = radii[i] + radii[j]
                if dist < sum_r:
                    factor = dist / sum_r * 0.999999
                    radii[i] *= factor
                    radii[j] *= factor

        return centers, radii

    best_score = -1.0
    best_packing = None

    layouts = generate_initial_layouts(n)
    
    # Add perturbed versions
    np.random.seed(1337)
    extra_layouts = []
    for c, r in layouts:
        for _ in range(3):
            c_pert = c + np.random.normal(0, 0.02, size=c.shape)
            r_pert = r.copy()
            extra_layouts.append((c_pert, r_pert))
    layouts.extend(extra_layouts)

    for idx, (init_c, init_r) in enumerate(layouts):
        if time_left() < 0.5:
            break

        # Optimization variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([init_c.flatten(), init_r])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            return -np.sum(x[2*n:])

        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        constraints = []

        # 1. Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            def make_bound_ineq(i, dim, sign):
                # dim: 0 for x, 1 for y; sign: +1 for lower, -1 for upper
                if sign == 1:
                    return lambda x: x[2*i + dim] - x[2*n + i]
                else:
                    return lambda x: 1.0 - x[2*i + dim] - x[2*n + i]

            constraints.append({'type': 'ineq', 'fun': make_bound_ineq(i, 0, 1)})
            constraints.append({'type': 'ineq', 'fun': make_bound_ineq(i, 0, -1)})
            constraints.append({'type': 'ineq', 'fun': make_bound_ineq(i, 1, 1)})
            constraints.append({'type': 'ineq', 'fun': make_bound_ineq(i, 1, -1)})

        # 2. Radii positive: r_i >= 1e-4
        for i in range(n):
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-4})

        # 3. Distance constraints between pairs
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_ineq(i, j):
                    def fun(x):
                        xi, yi = x[2*i], x[2*i+1]
                        xj, yj = x[2*j], x[2*j+1]
                        ri, rj = x[2*n+i], x[2*n+j]
                        dx = xi - xj
                        dy = yi - yj
                        return np.sqrt(dx*dx + dy*dy + 1e-16) - (ri + rj)
                    return fun
                constraints.append({'type': 'ineq', 'fun': make_dist_ineq(i, j)})

        # Run SLSQP
        try:
            time_per_run = min(2.0, max(0.2, time_left() / 2.0))
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_jac,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6, 'disp': False}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = enforce_validity(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
