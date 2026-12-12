"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def time_left():
        return time_budget - (time.perf_counter() - start_time)

    # Generate diverse initial layouts
    def get_initial_layouts():
        layouts = []
        
        # Layout 1: Hexagonal-like staggered rows with varied radii
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        coords = []
        for y in ys:
            for x in xs:
                coords.append([x, y])
        coords = np.array(coords[:n])
        
        # Assign varying radii (larger near center/corners, smaller in between)
        radii = np.ones(n) * 0.08
        for i in range(n):
            dist_center = np.linalg.norm(coords[i] - np.array([0.5, 0.5]))
            radii[i] = max(0.04, 0.12 - 0.1 * dist_center)
        layouts.append((coords, radii))
        
        # Layout 2: Corner/Edge heavy layout with mixed radii
        coords = []
        radii = []
        # 4 corners (large)
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for c in corners[:min(n, 4)]:
            coords.append(c)
            radii.append(0.14)
        # Remaining scattered
        np.random.seed(42)
        while len(coords) < n:
            pt = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
            coords.append(pt)
            radii.append(np.random.uniform(0.04, 0.09))
        layouts.append((np.array(coords), np.array(radii)))
        
        # Layout 3: Concentric rings / spiral
        coords = []
        radii = []
        for i in range(n):
            angle = i * 2.405  # golden angle
            r_dist = 0.05 + 0.38 * (i / max(1, n - 1))
            x = 0.5 + r_dist * np.cos(angle)
            y = 0.5 + r_dist * np.sin(angle)
            x = np.clip(x, 0.1, 0.9)
            y = np.clip(y, 0.1, 0.9)
            coords.append([x, y])
            radii.append(max(0.04, 0.1 - 0.05 * (i / n)))
        layouts.append((np.array(coords), np.array(radii)))

        return layouts

    def make_valid_and_score(centers, radii):
        # Clip centers so r <= x <= 1-r and r <= y <= 1-r
        for _ in range(3):
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
            
            # Fix overlaps by scaling radii down if needed
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    rt = radii[i] + radii[j]
                    if d < rt and d > 1e-12:
                        factor = d / rt * 0.9999
                        radii[i] *= factor
                        radii[j] *= factor
                    elif d <= 1e-12:
                        radii[i] *= 0.9
                        radii[j] *= 0.9

        return centers, radii, np.sum(radii)

    def optimize_layout(init_centers, init_radii, max_iter=150):
        x0 = np.concatenate([init_centers.flatten(), init_radii])

        def objective(x):
            rs = x[2*n:]
            return -np.sum(rs)

        def jacobian(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        # 1. Boundary constraints: r <= xi <= 1-r, r <= yi <= 1-r
        # 2. Distance constraints: dist(c_i, c_j) >= r_i + r_j
        
        constraints = []
        
        # Boundary constraints as inequality functions c(x) >= 0
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx] - x[2*n + idx]})
            # 1 - r_i - x_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx] - x[2*n + idx]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx+1] - x[2*n + idx]})
            # 1 - r_i - y_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[2*idx+1] - x[2*n + idx]})
            # r_i > 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*n + idx] - 0.01})

        # Pairwise distance constraints
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            constraints.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: (
                    (x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2 - (x[2*n+i] + x[2*n+j])**2
                )
            })

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=jacobian,
                constraints=constraints,
                options={'maxiter': max_iter, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                opt_x = res.x
                centers_opt = opt_x[:2*n].reshape((n, 2))
                radii_opt = opt_x[2*n:]
                return make_valid_and_score(centers_opt, radii_opt)
        except Exception:
            pass

        return make_valid_and_score(init_centers, init_radii)

    best_packing = None
    best_score = -1.0

    layouts = get_initial_layouts()
    
    # Try deterministic layouts first
    for init_c, init_r in layouts:
        if time_left() < 0.2:
            break
        c, r, score = optimize_layout(init_c, init_r, max_iter=120)
        if score > best_score:
            best_score = score
            best_packing = (c.copy(), r.copy())

    # Random restarts until time budget is nearly exhausted
    while time_left() > 0.3:
        if best_packing is not None:
            # Perturb best packing
            c_pert = best_packing[0] + np.random.normal(0, 0.02, (n, 2))
            r_pert = best_packing[1] * np.random.uniform(0.95, 1.05, n)
        else:
            c_pert = np.random.uniform(0.2, 0.8, (n, 2))
            r_pert = np.full(n, 0.05)
            
        c, r, score = optimize_layout(c_pert, r_pert, max_iter=80)
        if score > best_score:
            best_score = score
            best_packing = (c.copy(), r.copy())

    if best_packing is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r_val = 0.4 / (k + 1)
        centers = np.array([[(i + 1) * 0.9 / (k + 1), (j + 1) * 0.9 / (k + 1)] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r_val)
        best_packing = make_valid_and_score(centers, radii)[:2]

    # Final strict validation and shrinkage to guarantee tolerance 1e-9
    centers, radii = best_packing
    for i in range(n):
        radii[i] = max(radii[i], 1e-6)
        centers[i, 0] = np.clip(centers[i, 0], radii[i] + 1e-8, 1.0 - radii[i] - 1e-8)
        centers[i, 1] = np.clip(centers[i, 1], radii[i] + 1e-8, 1.0 - radii[i] - 1e-8)

    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            rt = radii[i] + radii[j]
            if d < rt + 1e-7:
                factor = (d - 1e-7) / rt
                if factor > 0:
                    radii[i] *= factor
                    radii[j] *= factor
                else:
                    radii[i] *= 0.9
                    radii[j] *= 0.9

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
