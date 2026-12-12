"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        # Scale down radii slightly and clamp to ensure strict validity
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        # Check overlaps and shrink if needed
        for _ in range(10):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, 0)
            r_sum = radii[:, None] + radii[None, :]
            violations = r_sum - dist
            np.fill_diagonal(violations, 0)
            max_viol = np.max(violations)
            if max_viol <= 1e-11:
                break
            radii *= 0.99
            # also clamp centers against boundaries
            centers[:, 0] = np.clip(centers[:, 0], radii, 1 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1 - radii)
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # 1. Grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        c = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r * 0.9)
        layouts.append((c, rad))
        
        # 2. Corner-edge-center heuristic: large in corners, medium on edges, small inside
        c2 = []
        rad2 = []
        # 4 corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for pt in corners[:min(n, 4)]:
            c2.append(pt)
            rad2.append(0.14)
        # Edges
        edges = [[0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88],
                 [0.3, 0.15], [0.7, 0.15], [0.15, 0.3], [0.15, 0.7],
                 [0.85, 0.3], [0.85, 0.7], [0.3, 0.85], [0.7, 0.85]]
        for pt in edges:
            if len(c2) < n:
                c2.append(pt)
                rad2.append(0.10)
        # Fill rest randomly inside
        while len(c2) < n:
            pt = [np.random.uniform(0.25, 0.75), np.random.uniform(0.25, 0.75)]
            c2.append(pt)
            rad2.append(0.07)
        layouts.append((np.array(c2), np.array(rad2)))

        # 3. Hexagonal-ish layout perturbation
        c3 = []
        rad3 = []
        rows = int(np.ceil(np.sqrt(n)))
        dx = 1.0 / (rows + 1)
        dy = 1.0 / (rows + 1)
        count = 0
        for i in range(rows):
            for j in range(rows):
                if count >= n:
                    break
                x = (i + 1) * dx + (0.05 * np.sin(count))
                y = (j + 1) * dy + (0.05 * np.cos(count))
                c3.append([np.clip(x, 0.1, 0.9), np.clip(y, 0.1, 0.9)])
                rad3.append(0.08)
                count += 1
        layouts.append((np.array(c3), np.array(rad3)))

        return layouts

    def optimize_layout(centers, radii):
        x0 = np.concatenate([centers.flatten(), radii])
        
        # bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.005, 0.4)) # r

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        def objective_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        def bound_cons_lower_x(x):
            return x[:2*n:2] - x[2*n:]
        def bound_cons_upper_x(x):
            return 1.0 - x[:2*n:2] - x[2*n:]
        def bound_cons_lower_y(x):
            return x[1:2*n:2] - x[2*n:]
        def bound_cons_upper_y(x):
            return 1.0 - x[1:2*n:2] - x[2*n:]

        cons.append({'type': 'ineq', 'fun': bound_cons_lower_x})
        cons.append({'type': 'ineq', 'fun': bound_cons_upper_x})
        cons.append({'type': 'ineq', 'fun': bound_cons_lower_y})
        cons.append({'type': 'ineq', 'fun': bound_cons_upper_y})

        # Pairwise distance constraints: dist(i, j) >= r_i + r_j
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        
        def pair_cons(x):
            res = np.zeros(len(pairs))
            coords = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            for idx, (i, j) in enumerate(pairs):
                dx = coords[i, 0] - coords[j, 0]
                dy = coords[i, 1] - coords[j, 1]
                dist = np.sqrt(dx*dx + dy*dy)
                res[idx] = dist - (r[i] + r[j])
            return res

        cons.append({'type': 'ineq', 'fun': pair_cons})

        # Run SLSQP with a short iteration limit to fit time budget
        res = minimize(objective, x0, method='SLSQP', jac=objective_jac, bounds=bounds,
                       constraints=cons, options={'maxiter': 80, 'ftol': 1e-4})
        
        if res.success or res.nit > 0:
            opt_x = res.x
            opt_centers = opt_x[:2*n].reshape((n, 2))
            opt_radii = opt_x[2*n:]
            return opt_centers, opt_radii
        return centers, radii

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts()
    
    # Add random jittered versions if time permits
    while time.perf_counter() - start_time < time_budget * 0.7:
        if not layouts:
            break
        c, r = layouts.pop(0)
        
        # Try optimization
        try:
            oc, orad = optimize_layout(c, r)
            oc, orad = make_valid(oc, orad)
            if is_valid(oc, orad):
                score = np.sum(orad)
                if score > best_score:
                    best_score = score
                    best_centers = oc
                    best_radii = orad
        except Exception:
            pass

        # Generate new perturbed layout for next iteration
        if time.perf_counter() - start_time < time_budget * 0.6:
            noise = np.random.normal(0, 0.03, c.shape)
            new_c = np.clip(c + noise, 0.1, 0.9)
            layouts.append((new_c, r * 0.95))

    if best_centers is None:
        # Fallback to simple valid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
