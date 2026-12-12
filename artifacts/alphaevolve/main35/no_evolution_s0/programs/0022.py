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

    # Generate multiple initial guesses to explore different packing configurations.
    guesses = []

    # Guess 1: Hexagonal-like / perturbed grid with varying radii
    k = int(np.ceil(np.sqrt(n)))
    xs = np.linspace(0.1, 0.9, k)
    ys = np.linspace(0.1, 0.9, k)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    
    # Give some larger radii to corners and center
    rs = np.full(n, 0.5 / k)
    for i in range(n):
        # Distances to corners
        d_corners = min(pts[i, 0], 1 - pts[i, 0]) + min(pts[i, 1], 1 - pts[i, 1])
        rs[i] = np.clip(0.05 + 0.08 * (1.0 - d_corners), 0.03, 0.15)
    guesses.append((pts, rs))

    # Guess 2: Corner-heavy layout
    pts2 = np.random.uniform(0.15, 0.85, size=(n, 2))
    # Place some near boundaries
    if n >= 4:
        pts2[0] = [0.1, 0.1]
        pts2[1] = [0.9, 0.1]
        pts2[2] = [0.1, 0.9]
        pts2[3] = [0.9, 0.9]
    rs2 = np.full(n, 0.08)
    guesses.append((pts2, rs2))

    # Guess 3: Random jittered grid
    np.random.seed(42)
    pts3 = pts + np.random.normal(0, 0.02, size=pts.shape)
    pts3 = np.clip(pts3, 0.05, 0.95)
    rs3 = np.full(n, 0.06)
    guesses.append((pts3, rs3))

    best_centers = None
    best_radii = None
    best_score = -1.0

    for init_pts, init_rs in guesses:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        # Flatten variables: [x0, y0, ..., xn-1, yn-1, r0, ..., rn-1]
        x0 = np.concatenate([init_pts.ravel(), init_rs.ravel()])

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        def obj_grad(x):
            grad = np.zeros(3 * n)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        def constraints_fun(x):
            pts_c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            
            # 1. Square containment: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
            # Which is x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
            box_low = pts_c - r[:, None]
            box_high = 1.0 - pts_c - r[:, None]
            box_cons = np.concatenate([box_low.ravel(), box_high.ravel()])
            
            # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
            pair_cons = []
            for i in range(n):
                for j in range(i + 1, n):
                    dx = pts_c[i, 0] - pts_c[j, 0]
                    dy = pts_c[i, 1] - pts_c[j, 1]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    pair_cons.append(dist - (r[i] + r[j]))
            
            return np.concatenate([box_cons, np.array(pair_cons), r])

        # Bounds: positions in [0, 1], radii in [0.01, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        cons = {'type': 'ineq', 'fun': constraints_fun}

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                cand_centers = res.x[:2*n].reshape((n, 2))
                cand_radii = res.x[2*n:]
                
                # Verify validity and strict containment / non-overlap with tolerance 1e-9
                valid = True
                # Check box
                for i in range(n):
                    ri = cand_radii[i]
                    xi, yi = cand_centers[i]
                    if ri <= 0 or xi - ri < -1e-9 or xi + ri > 1.0 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1.0 + 1e-9:
                        valid = False
                        break
                # Check pairs
                if valid:
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.linalg.norm(cand_centers[i] - cand_centers[j])
                            if d < (cand_radii[i] + cand_radii[j]) - 1e-9:
                                valid = False
                                break
                        if not valid:
                            break

                if valid:
                    # Final cleanup / safe shrink to guarantee strict validity
                    for i in range(n):
                        xi, yi = cand_centers[i]
                        cand_radii[i] = min(cand_radii[i], xi, 1 - xi, yi, 1 - yi)
                    
                    # Shrink slightly to satisfy all pair distances robustly
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.linalg.norm(cand_centers[i] - cand_centers[j])
                            sum_r = cand_radii[i] + cand_radii[j]
                            if d < sum_r:
                                factor = d / sum_r * 0.999999999
                                cand_radii[i] *= factor
                                cand_radii[j] *= factor

                    score = np.sum(cand_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = cand_centers.copy()
                        best_radii = cand_radii.copy()
        except Exception:
            continue

    # Fallback if optimization didn't produce a valid result
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
