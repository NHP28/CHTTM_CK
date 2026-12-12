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

    # Generate initial candidates with different structural heuristics
    candidates = []

    # Candidate 1: Hexagonal-like staggered grid
    rows = int(np.ceil(np.sqrt(n)))
    cols = int(np.ceil(n / rows))
    dx = 1.0 / (cols + 1)
    dy = 1.0 / (rows + 1)
    r_init = min(dx, dy) * 0.4
    coords = []
    for i in range(rows):
        for j in range(cols):
            if len(coords) < n:
                x = (j + 1) * dx + (0.5 * dx if i % 2 == 1 else 0)
                y = (i + 1) * dy
                coords.append([x, y])
    coords = np.array(coords[:n])
    # Clip to be safe
    coords = np.clip(coords, r_init, 1.0 - r_init)
    radii_init = np.full(n, r_init)
    candidates.append((coords, radii_init))

    # Candidate 2: Random diverse radii (mix of large and small)
    np.random.seed(42)
    coords = np.random.uniform(0.1, 0.9, size=(n, 2))
    radii_init = np.random.uniform(0.03, 0.1, size=(n,))
    candidates.append((coords, radii_init))

    # Candidate 3: Concentric / spiral-ish
    angles = np.linspace(0, 4 * np.pi, n)
    radii_spiral = np.linspace(0.1, 0.4, n)
    coords = np.column_stack([0.5 + radii_spiral * np.cos(angles), 0.5 + radii_spiral * np.sin(angles)])
    r_sp = np.full(n, 0.05)
    coords = np.clip(coords, 0.05, 0.95)
    candidates.append((coords, r_sp))

    best_packing = None
    best_score = -1.0

    # Constraints and optimization setup
    # Variables: x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1} -> size 3n
    def pack_vars(c, r):
        return np.concatenate([c[:, 0], c[:, 1], r])

    def unpack_vars(v):
        c = np.column_stack([v[:n], v[n:2*n]])
        r = v[2*n:]
        return c, r

    # Non-overlap constraints: dist(i, j) >= r_i + r_j -> dist^2 - (r_i + r_j)^2 >= 0
    num_pairs = n * (n - 1) // 2
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def constraint_func(v):
        c, r = unpack_vars(v)
        cons = []
        # Containment: r <= x <= 1-r, r <= y <= 1-r
        for i in range(n):
            cons.append(c[i, 0] - r[i])
            cons.append(1.0 - r[i] - c[i, 0])
            cons.append(c[i, 1] - r[i])
            cons.append(1.0 - r[i] - c[i, 1])
            cons.append(r[i] - 1e-5)  # r > 0

        # Non-overlap
        for i, j in pairs:
            dx = c[i, 0] - c[j, 0]
            dy = c[i, 1] - c[j, 1]
            dist_sq = dx*dx + dy*dy
            min_dist = r[i] + r[j]
            cons.append(dist_sq - min_dist*min_dist)

        return np.array(cons)

    def objective(v):
        # We want to maximize sum of radii, so minimize negative sum
        r = v[2*n:]
        return -np.sum(r)

    # Jacobian of objective
    def objective_jac(v):
        grad = np.zeros(3 * n)
        grad[2*n:] = -1.0
        return grad

    # Try optimizing each candidate as long as time permits
    for idx, (c_init, r_init) in enumerate(candidates):
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        # Ensure initial is valid by shrinking radii if needed
        # Simple feasibility correction
        r_init = np.clip(r_init, 0.01, 0.2)
        v0 = pack_vars(c_init, r_init)

        # Bounds: x, y in [0, 1], r in [1e-4, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-4, 0.5)] * n

        try:
            res = minimize(
                objective,
                v0,
                method='SLSQP',
                jac=objective_jac,
                constraints={'type': 'ineq', 'fun': constraint_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )

            if res.success or res.status in [0, 4]:  # 4 is maxiter reached, often valid
                c_opt, r_opt = unpack_vars(res.x)
                # Verify and strictly enforce validity by slightly shrinking
                valid = True
                for i in range(n):
                    if c_opt[i, 0] - r_opt[i] < 0 or c_opt[i, 0] + r_opt[i] > 1: valid = False
                    if c_opt[i, 1] - r_opt[i] < 0 or c_opt[i, 1] + r_opt[i] > 1: valid = False
                    if r_opt[i] <= 0: valid = False
                for i, j in pairs:
                    dist = np.hypot(c_opt[i, 0] - c_opt[j, 0], c_opt[i, 1] - c_opt[j, 1])
                    if dist < r_opt[i] + r_opt[j] - 1e-9:
                        valid = False

                if valid:
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    # If optimization didn't yield anything, fallback to a safe grid packing
    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)

    # Final safety scaling to guarantee exact validity within tolerance 1e-9
    c_final, r_final = best_packing
    # Ensure all constraints are strictly satisfied with margin 1e-8
    margin = 1e-8
    for _ in range(3):
        for i in range(n):
            r_final[i] = min(r_final[i], c_final[i, 0] - margin, 1.0 - margin - c_final[i, 0],
                             c_final[i, 1] - margin, 1.0 - margin - c_final[i, 1])
        for i, j in pairs:
            dist = np.hypot(c_final[i, 0] - c_final[j, 0], c_final[i, 1] - c_final[j, 1])
            s = r_final[i] + r_final[j]
            if dist < s + margin:
                factor = (dist - margin) / s if s > 0 else 1.0
                if factor < 1.0:
                    r_final[i] *= factor * 0.999
                    r_final[j] *= factor * 0.999

    r_final = np.maximum(r_final, 1e-6)
    return c_final, r_final
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
