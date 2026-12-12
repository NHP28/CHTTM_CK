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

    def get_time_left():
        return time_budget - (time.perf_counter() - start_time)

    # Helper to generate different initial layouts
    def generate_initial_layout():
        # Layout 1: Corners and edges larger, center smaller (hierarchical/heterogeneous)
        # 4 corners, 8 edge centers, 14 interior
        centers = []
        radii = []
        
        # Add corners
        corner_r = 0.08
        corners = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
        for c in corners:
            centers.append(c)
            radii.append(corner_r)

        # Add some edge circles
        edge_r = 0.06
        edges = [
            [0.33, edge_r], [0.66, edge_r],
            [edge_r, 0.33], [edge_r, 0.66],
            [1-edge_r, 0.33], [1-edge_r, 0.66],
            [0.33, 1-edge_r], [0.66, 1-edge_r]
        ]
        for e in edges:
            centers.append(e)
            radii.append(edge_r)

        # Fill remaining with grid inside
        rem = n - len(centers)
        k = int(np.ceil(np.sqrt(rem)))
        step = 1.0 / (k + 1)
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    x = (i + 1) * step
                    y = (j + 1) * step
                    r = min(x, 1-x, y, 1-y, 0.05)
                    centers.append([x, y])
                    radii.append(max(r, 0.03))

        return np.array(centers[:n]), np.array(radii[:n])

    def generate_hex_layout():
        # Hexagonal-like grid with varied sizes
        centers = []
        radii = []
        # Row-based filling
        rows = 5
        count = 0
        for r_idx in range(rows):
            y = (r_idx + 0.5) / rows
            cols = 5 if r_idx % 2 == 0 else 6
            for c_idx in range(cols):
                if count >= n:
                    break
                x = (c_idx + (0.5 if r_idx % 2 != 0 else 0)) / 5.5
                x = np.clip(x, 0.05, 0.95)
                y_c = np.clip(y, 0.05, 0.95)
                centers.append([x, y_c])
                radii.append(0.04)
                count += 1
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii.append(0.03)
        return np.array(centers[:n]), np.array(radii[:n])

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Number of restarts based on time budget
    max_restarts = 15 if time_budget > 2.0 else 3
    
    for restart in range(max_restarts):
        if get_time_left() < 0.2:
            break

        if restart == 0:
            centers_init, radii_init = generate_initial_layout()
        elif restart == 1:
            centers_init, radii_init = generate_hex_layout()
        else:
            # Perturbed best or random layout
            if best_centers is not None:
                centers_init = best_centers + np.random.normal(0, 0.02, best_centers.shape)
                centers_init = np.clip(centers_init, 0.05, 0.95)
                radii_init = best_radii * np.random.uniform(0.9, 1.1, size=n)
            else:
                centers_init, radii_init = generate_initial_layout()
                centers_init += np.random.normal(0, 0.05, centers_init.shape)
                centers_init = np.clip(centers_init, 0.05, 0.95)

        # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers_init[:, 0], centers_init[:, 1], radii_init])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(vars):
            rs = vars[2*n:]
            return -np.sum(rs)

        # Constraints
        constraints = []

        # 1. Box constraints for centers and radii
        # r_i <= x_i <= 1 - r_i
        # r_i <= y_i <= 1 - r_i
        # r_i >= 1e-4
        bounds = []
        for i in range(n):
            bounds.append((1e-4, 1.0 - 1e-4)) # x_i
        for i in range(n):
            bounds.append((1e-4, 1.0 - 1e-4)) # y_i
        for i in range(n):
            bounds.append((1e-4, 0.5))        # r_i

        # Boundary constraints as explicit inequality functions for SLSQP
        def box_constraints(vars):
            xs = vars[:n]
            ys = vars[n:2*n]
            rs = vars[2*n:]
            res = []
            for i in range(n):
                res.append(xs[i] - rs[i])
                res.append(1.0 - rs[i] - xs[i])
                res.append(ys[i] - rs[i])
                res.append(1.0 - rs[i] - ys[i])
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': box_constraints})

        # Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        def pair_constraints(vars):
            xs = vars[:n]
            ys = vars[n:2*n]
            rs = vars[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dx = xs[i] - xs[j]
                    dy = ys[i] - ys[j]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    res.append(dist - (rs[i] + rs[j]))
            return np.array(res)

        constraints.append({'type': 'ineq', 'fun': pair_constraints})

        # Run optimizer with remaining time
        time_left = get_time_left()
        if time_left < 0.1:
            break

        max_iter = min(150, int(time_left * 50))
        if max_iter < 10:
            max_iter = 10

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': max_iter, 'ftol': 1e-6, 'disp': False}
            )

            if res.success or res.fun < -0.1:
                sol = res.x
                c_opt = np.column_stack((sol[:n], sol[n:2*n]))
                r_opt = sol[2*n:]
                
                # Verify validity and strict non-overlap
                valid = True
                # Check bounds
                for i in range(n):
                    if r_opt[i] <= 0 or c_opt[i, 0] - r_opt[i] < -1e-7 or c_opt[i, 0] + r_opt[i] > 1 + 1e-7:
                        valid = False
                    if c_opt[i, 1] - r_opt[i] < -1e-7 or c_opt[i, 1] + r_opt[i] > 1 + 1e-7:
                        valid = False
                
                # Check overlaps
                for i in range(n):
                    for j in range(i + 1, n):
                        d = np.linalg.norm(c_opt[i] - c_opt[j])
                        if d < (r_opt[i] + r_opt[j]) - 1e-7:
                            valid = False

                if valid:
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt.copy()
                        best_radii = r_opt.copy()
        except Exception:
            pass

    if best_centers is not None:
        # Final safety shrink to guarantee 1e-9 tolerance compliance
        best_radii *= 0.999999
        return best_centers, best_radii

    # Fallback: simple grid if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
