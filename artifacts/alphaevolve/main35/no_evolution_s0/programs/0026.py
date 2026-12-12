"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        # Ensure all circles are strictly inside the unit square
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            radii[i] = max(radii[i], 1e-6)

        # Resolve overlaps and boundary violations iteratively
        for _ in range(50):
            changed = False
            for i in range(n):
                r_i = radii[i]
                x, y = centers[i]
                # Boundaries
                if x - r_i < 0:
                    radii[i] = x
                    r_i = radii[i]
                if x + r_i > 1:
                    radii[i] = 1 - x
                    r_i = radii[i]
                if y - r_i < 0:
                    radii[i] = y
                    r_i = radii[i]
                if y + r_i > 1:
                    radii[i] = 1 - y
                    r_i = radii[i]

            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-9:
                            continue
                        excess = min_d - d
                        # shrink both proportionally
                        s = radii[i] / (radii[i] + radii[j])
                        radii[i] = max(1e-6, radii[i] - excess * s)
                        radii[j] = max(1e-6, radii[j] - excess * (1 - s))
        return centers, radii

    def evaluate(centers, radii):
        return np.sum(radii)

    # Generate initial candidates
    candidates = []

    # 1. Grid layout with varying radii
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / k
    c_grid = np.array([[(2 * i + 1) * r_init, (2 * j + 1) * r_init] for i in range(k) for j in range(k)][:n])
    r_grid = np.full(n, r_init * 0.9)
    candidates.append((c_grid, r_grid))

    # 2. Random layout with some larger and smaller circles
    np.random.seed(42)
    for _ in range(3):
        c_rand = np.random.uniform(0.2, 0.8, size=(n, 2))
        r_rand = np.random.uniform(0.03, 0.12, size=(n,))
        c_rand, r_rand = make_valid(c_rand, r_rand)
        candidates.append((c_rand, r_rand))

    # 3. Corner/Edge biased layout
    c_edge = np.zeros((n, 2))
    r_edge = np.full(n, 0.05)
    # Corners
    if n >= 4:
        c_edge[0] = [0.15, 0.15]
        c_edge[1] = [0.85, 0.15]
        c_edge[2] = [0.15, 0.85]
        c_edge[3] = [0.85, 0.85]
        r_edge[:4] = 0.12
    idx = 4
    while idx < n:
        c_edge[idx] = np.random.uniform(0.2, 0.8, size=(2,))
        r_edge[idx] = 0.06
        idx += 1
    c_edge, r_edge = make_valid(c_edge, r_edge)
    candidates.append((c_edge, r_edge))

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Constraints for SLSQP
    # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    def objective(v):
        return -np.sum(v[2*n:])

    def constraints_func(v):
        x = v[:n]
        y = v[n:2*n]
        r = v[2*n:]
        
        # Containment constraints: r <= x <= 1-r, r <= y <= 1-r
        # -> x - r >= 0, 1 - x - r >= 0, y - r >= 0, 1 - y - r >= 0
        con = []
        for i in range(n):
            con.append(x[i] - r[i])
            con.append(1.0 - x[i] - r[i])
            con.append(y[i] - r[i])
            con.append(1.0 - y[i] - r[i])
            con.append(r[i] - 1e-5) # min radius

        # Non-overlap constraints: dist(i, j) >= r_i + r_j
        # -> (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                dx = x[i] - x[j]
                dy = y[i] - y[j]
                dist_sq = dx*dx + dy*dy
                min_dist = r[i] + r[j]
                con.append(dist_sq - min_dist*min_dist)
                
        return np.array(con)

    # Run optimizer on candidates
    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        c_init, r_init = make_valid(c_init, r_init)
        v0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])

        # Bounds: x, y in [0, 1], r in [0, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            # Time limit per optimization using maxiter or just checking time
            res = scipy.optimize.minimize(
                objective,
                v0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-4}
            )
            if res.success or res.nit > 0:
                v = res.x
                c = np.column_stack((v[:n], v[n:2*n]))
                rad = v[2*n:]
                c, rad = make_valid(c, rad)
                score = evaluate(c, rad)
                if score > best_score:
                    best_score = score
                    best_centers = c.copy()
                    best_radii = rad.copy()
        except Exception:
            pass

    if best_centers is None:
        best_centers, best_radii = c_grid, r_grid

    # Final strict validation pass
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
