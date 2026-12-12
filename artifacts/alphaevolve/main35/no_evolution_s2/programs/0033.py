"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()
    
    # Fallback initial packing
    k = int(np.ceil(np.sqrt(n)))
    r_fallback = 0.5 / k
    best_centers = np.array([[(2 * i + 1) * r_fallback, (2 * j + 1) * r_fallback] for i in range(k) for j in range(k)][:n])
    best_radii = np.full(n, r_fallback * 0.95)
    best_score = np.sum(best_radii)

    def generate_initial_guess(n, seed):
        rng = np.random.default_rng(seed)
        # Try a few different layout strategies
        strategy = rng.integers(0, 4)
        if strategy == 0:
            # Grid with varied sizes (larger corners/edges)
            k = int(np.ceil(np.sqrt(n)))
            pts = []
            rads = []
            for i in range(k):
                for j in range(k):
                    if len(pts) >= n:
                        break
                    x = (i + 0.5) / k
                    y = (j + 0.5) / k
                    pts.append([x, y])
                    # Corners/edges larger
                    if i in (0, k-1) or j in (0, k-1):
                        rads.append(0.5 / k * 1.1)
                    else:
                        rads.append(0.5 / k * 0.8)
            pts = np.array(pts[:n])
            rads = np.array(rads[:n])
        elif strategy == 1:
            # Hexagonal-ish layout
            pts = []
            rads = []
            rows = int(np.ceil(np.sqrt(n)))
            cols = int(np.ceil(n / rows))
            r = 0.5 / max(rows, cols)
            idx = 0
            for r_idx in range(rows):
                for c_idx in range(cols):
                    if idx >= n:
                        break
                    offset = 0.5 * r if (r_idx % 2 == 1) else 0.0
                    x = offset + (c_idx + 0.5) * 2 * r
                    y = (r_idx + 0.5) * r * np.sqrt(3)
                    # Clip to valid range
                    x = np.clip(x, r, 1 - r)
                    y = np.clip(y, r, 1 - r)
                    pts.append([x, y])
                    rads.append(r * 0.95)
                    idx += 1
            pts = np.array(pts[:n])
            rads = np.array(rads[:n])
        else:
            # Random perturb from a good grid or purely random inside
            pts = rng.uniform(0.15, 0.85, size=(n, 2))
            rads = rng.uniform(0.04, 0.08, size=(n,))
        
        # Ensure initial validity (rough check/push apart)
        x0 = np.concatenate([pts[:, 0], pts[:, 1], rads])
        return x0

    def make_valid(centers, radii):
        # Scale down slightly to ensure strictly valid
        n = len(radii)
        for _ in range(5):
            valid = True
            # Check bounds
            for i in range(n):
                x, y = centers[i]
                r = radii[i]
                if x - r < 0 or x + r > 1 or y - r < 0 or y + r > 1:
                    valid = False
                    d = min(x, 1-x, y, 1-y)
                    radii[i] = max(1e-5, d * 0.99)
            # Check overlaps
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if dist < min_d:
                        valid = False
                        factor = dist / min_d * 0.995
                        radii[i] *= factor
                        radii[j] *= factor
            if valid:
                break
        return centers, radii

    # Objective: maximize sum of radii -> minimize negative sum of radii
    def objective(x):
        radii = x[2*n:]
        return -np.sum(radii)

    def obj_grad(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    # Constraints
    # 1. Containment: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
    # 2. Non-overlap: dist(i, j) >= r_i + r_j
    
    def constraint_containment_lower_x(x):
        return x[:n] - x[2*n:]

    def constraint_containment_upper_x(x):
        return 1.0 - x[2*n:] - x[:n]

    def constraint_containment_lower_y(x):
        return x[n:2*n] - x[2*n:]

    def constraint_containment_upper_y(x):
        return 1.0 - x[2*n:] - x[n:2*n]

    def constraint_non_overlap(x):
        cx = x[:n]
        cy = x[n:2*n]
        r = x[2*n:]
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.sqrt((cx[i] - cx[j])**2 + (cy[i] - cy[j])**2)
                res.append(dist - (r[i] + r[j]))
        return np.array(res)

    # Bounds for variables: x, y in [0, 1], r in [1e-5, 0.5]
    bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

    constraints = [
        {'type': 'ineq', 'fun': constraint_containment_lower_x},
        {'type': 'ineq', 'fun': constraint_containment_upper_x},
        {'type': 'ineq', 'fun': constraint_containment_lower_y},
        {'type': 'ineq', 'fun': constraint_containment_upper_y},
        {'type': 'ineq', 'fun': constraint_non_overlap}
    ]

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        x0 = generate_initial_guess(n, seed)
        seed += 1

        # Quick fix to make x0 feasible before optimization
        cx = x0[:n]
        cy = x0[n:2*n]
        r = x0[2*n:]
        # Clip centers and reduce radii
        cx = np.clip(cx, 0.1, 0.9)
        cy = np.clip(cy, 0.1, 0.9)
        r = np.clip(r, 0.01, 0.08)
        cx, r = make_valid(np.column_stack([cx, cy]), r)
        x0 = np.concatenate([cx[:, 0], cx[:, 1], r])

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.status in (0, 4):  # 4 is maxiter reached, often still good
                x_opt = res.x
                centers_opt = np.column_stack([x_opt[:n], x_opt[n:2*n]])
                radii_opt = x_opt[2*n:]
                centers_opt, radii_opt = make_valid(centers_opt, radii_opt)
                score = np.sum(radii_opt)
                if score > best_score:
                    # Final strict validation check
                    valid = True
                    for i in range(n):
                        xi, yi = centers_opt[i]
                        ri = radii_opt[i]
                        if ri <= 0 or xi - ri < -1e-9 or xi + ri > 1 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1 + 1e-9:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(centers_opt[i] - centers_opt[j]) < radii_opt[i] + radii_opt[j] - 1e-9:
                                valid = False
                    if valid and score > best_score:
                        best_score = score
                        best_centers = centers_opt.copy()
                        best_radii = radii_opt.copy()
        except Exception:
            pass

    # Ensure absolute final strict validity
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
