"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()

    def get_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal-ish grid with varied radii
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        centers = []
        radii = []
        for i in range(cols):
            for j in range(rows):
                if len(centers) >= n:
                    break
                x = (i + 0.5) / cols
                y = (j + 0.5) / rows
                centers.append([x, y])
                # Larger near center, smaller near boundary or vice versa
                r = 0.5 / max(cols, rows) * (0.8 + 0.4 * np.random.rand())
                radii.append(r)
        layouts.append((np.array(centers), np.array(radii)))

        # 2. Concentric / Ring layout with large corners
        centers = []
        radii = []
        # corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(0.15)
        while len(centers) < n:
            angle = len(centers) * 2.4
            rad = 0.25 + 0.2 * np.random.rand()
            cx = 0.5 + rad * np.cos(angle)
            cy = 0.5 + rad * np.sin(angle)
            r = 0.05 + 0.08 * np.random.rand()
            # clip to valid box assuming r
            cx = np.clip(cx, r, 1 - r)
            cy = np.clip(cy, r, 1 - r)
            centers.append([cx, cy])
            radii.append(r)
        layouts.append((np.array(centers), np.array(radii)))

        # 3. Random valid-ish layout
        centers = np.random.uniform(0.1, 0.9, (n, 2))
        radii = np.random.uniform(0.03, 0.1, (n,))
        layouts.append((centers, radii))

        return layouts

    def objective(x_vars):
        # We want to maximize sum of radii -> minimize negative sum
        return -np.sum(x_vars[2 * n:])

    def objective_grad(x_vars):
        grad = np.zeros(3 * n)
        grad[2 * n:] = -1.0
        return grad

    def make_constraints():
        cons = []
        # Box constraints: r <= x <= 1-r, r <= y <= 1-r  =>  x - r >= 0, 1 - r - x >= 0
        for i in range(n):
            def make_box_ineq(i, dim, sign):
                # sign +1: coord - r >= 0
                # sign -1: 1 - r - coord >= 0
                if sign > 0:
                    return lambda x: x[2 * i + dim] - x[2 * n + i]
                else:
                    return lambda x: 1.0 - x[2 * n + i] - x[2 * i + dim]
            
            cons.append({'type': 'ineq', 'fun': make_box_ineq(i, 0, 1)})
            cons.append({'type': 'ineq', 'fun': make_box_ineq(i, 0, -1)})
            cons.append({'type': 'ineq', 'fun': make_box_ineq(i, 1, 1)})
            cons.append({'type': 'ineq', 'fun': make_box_ineq(i, 1, -1)})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_ineq(i, j):
                    return lambda x: (
                        (x[2 * i] - x[2 * j]) ** 2 +
                        (x[2 * i + 1] - x[2 * j + 1]) ** 2 -
                        (x[2 * n + i] + x[2 * n + j]) ** 2
                    )
                cons.append({'type': 'ineq', 'fun': make_overlap_ineq(i, j)})

        return cons

    constraints = make_constraints()

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts(n)
    
    # Add perturbed versions
    extra_layouts = []
    for centers, radii in layouts:
        for _ in range(2):
            c_pert = centers + np.random.normal(0, 0.02, centers.shape)
            r_pert = np.clip(radii + np.random.normal(0, 0.01, radii.shape), 0.01, 0.4)
            extra_layouts.append((c_pert, r_pert))
    layouts.extend(extra_layouts)

    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        # Pack into x vector: [x0, y0, x1, y1, ..., r0, r1, ...]
        x0 = np.zeros(3 * n)
        for i in range(n):
            x0[2 * i] = centers[i, 0]
            x0[2 * i + 1] = centers[i, 1]
            x0[2 * n + i] = max(0.01, radii[i])

        # Ensure initial guess is feasible by shrinking radii if needed
        for _ in range(5):
            feasible = True
            for i in range(n):
                r = x0[2 * n + i]
                x0[2 * i] = np.clip(x0[2 * i], r, 1 - r)
                x0[2 * i + 1] = np.clip(x0[2 * i + 1], r, 1 - r)
            for i in range(n):
                for j in range(i + 1, n):
                    dx = x0[2 * i] - x0[2 * j]
                    dy = x0[2 * i + 1] - x0[2 * j + 1]
                    dist = np.sqrt(dx*dx + dy*dy)
                    req = x0[2 * n + i] + x0[2 * n + j]
                    if dist < req:
                        feasible = False
                        # shrink both slightly
                        factor = 0.95 * dist / max(req, 1e-8)
                        x0[2 * n + i] *= factor
                        x0[2 * n + j] *= factor
            if feasible:
                break

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )

            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    # Validate and extract
                    c_cand = np.zeros((n, 2))
                    r_cand = np.zeros(n)
                    for i in range(n):
                        c_cand[i, 0] = res.x[2 * i]
                        c_cand[i, 1] = res.x[2 * i + 1]
                        r_cand[i] = res.x[2 * n + i]
                    
                    # Final safety shrink to guarantee validity with 1e-9 tolerance
                    valid = True
                    for i in range(n):
                        if r_cand[i] <= 0 or c_cand[i, 0] < r_cand[i] or c_cand[i, 0] > 1 - r_cand[i] or \
                           c_cand[i, 1] < r_cand[i] or c_cand[i, 1] > 1 - r_cand[i]:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            dist = np.linalg.norm(c_cand[i] - c_cand[j])
                            if dist < r_cand[i] + r_cand[j]:
                                valid = False
                    
                    if valid and score > best_score:
                        best_score = score
                        best_centers = c_cand
                        best_radii = r_cand
        except Exception:
            pass

    if best_centers is not None:
        # Extra safety scaling down by 1e-7 to avoid any floating-point edge violations
        best_radii *= (1.0 - 1e-7)
        return best_centers, best_radii

    # Fallback if optimization didn't succeed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
