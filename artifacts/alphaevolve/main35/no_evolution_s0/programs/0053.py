"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        # Scale down radii if necessary to fix minor numerical violations
        for _ in range(5):
            for i in range(n):
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        if s > 0:
                            factor = d / s
                            radii[i] *= factor * 0.999999
                            radii[j] *= factor * 0.999999
        radii = np.maximum(radii, 1e-6)
        return centers, radii

    def generate_initials(n):
        inits = []
        
        # 1. Perturbed grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        c = []
        for i in range(k):
            for j in range(k):
                if len(c) < n:
                    c.append([(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k])
        centers = np.array(c)
        radii = np.full(n, r * 0.9)
        inits.append((centers, radii))

        # 2. Hexagonal / staggered rows
        c = []
        rows = int(np.ceil(np.sqrt(n)))
        y_step = 1.0 / (rows + 1)
        idx = 0
        for r_idx in range(rows):
            cols = rows if r_idx % 2 == 0 else rows - 1
            x_step = 1.0 / (cols + 1)
            for c_idx in range(cols):
                if idx < n:
                    x = (c_idx + 1) * x_step
                    y = (r_idx + 1) * y_step
                    c.append([x, y])
                    idx += 1
        centers = np.array(c[:n])
        radii = np.full(n, 0.04)
        inits.append((centers, radii))

        # 3. Corner/Edge heavy + random interior
        np.random.seed(42)
        for _ in range(3):
            centers = np.random.uniform(0.15, 0.85, size=(n, 2))
            # Place some near corners/edges
            if n >= 4:
                centers[0] = [0.1, 0.1]
                centers[1] = [0.9, 0.1]
                centers[2] = [0.1, 0.9]
                centers[3] = [0.9, 0.9]
            radii = np.full(n, 0.05)
            inits.append((centers, radii))

        return inits

    def objective(x):
        # Maximize sum of radii -> minimize negative sum
        return -np.sum(x[2*n:])

    def obj_grad(x):
        grad = np.zeros(3*n)
        grad[2*n:] = -1.0
        return grad

    # Constraints
    # 1. Boundary: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
    # Equivalent to: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
    def boundary_constr(x):
        c_x = x[:n]
        c_y = x[n:2*n]
        r = x[2*n:]
        res = np.concatenate([
            c_x - r,
            1.0 - c_x - r,
            c_y - r,
            1.0 - c_y - r,
            r - 1e-5
        ])
        return res

    def boundary_jac(x):
        # Jacobian of boundary constraints
        # shape: (4n + n, 3n)
        J = np.zeros((5*n, 3*n))
        for i in range(n):
            # c_x - r >= 0
            J[i, i] = 1.0
            J[i, 2*n + i] = -1.0
            # 1 - c_x - r >= 0
            J[n + i, i] = -1.0
            J[n + i, 2*n + i] = -1.0
            # c_y - r >= 0
            J[2*n + i, n + i] = 1.0
            J[2*n + i, 2*n + i] = -1.0
            # 1 - c_y - r >= 0
            J[3*n + i, n + i] = -1.0
            J[3*n + i, 2*n + i] = -1.0
            # r >= 1e-5
            J[4*n + i, 2*n + i] = 1.0
        return J

    # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
    # dist^2 - (r_i + r_j)^2 >= 0
    pair_i, pair_j = [], []
    for i in range(n):
        for j in range(i + 1, n):
            pair_i.append(i)
            pair_j.append(j)
    pair_i = np.array(pair_i)
    pair_j = np.array(pair_j)
    num_pairs = len(pair_i)

    def overlap_constr(x):
        c_x = x[:n]
        c_y = x[n:2*n]
        r = x[2*n:]
        xi, xj = c_x[pair_i], c_x[pair_j]
        yi, yj = c_y[pair_i], c_y[pair_j]
        ri, rj = r[pair_i], r[pair_j]
        dx = xi - xj
        dy = yi - yj
        dist_sq = dx**2 + dy**2
        min_dist = ri + rj
        return dist_sq - min_dist**2

    def overlap_jac(x):
        c_x = x[:n]
        c_y = x[n:2*n]
        r = x[2*n:]
        J = np.zeros((num_pairs, 3*n))
        xi, xj = c_x[pair_i], c_x[pair_j]
        yi, yj = c_y[pair_i], c_y[pair_j]
        ri, rj = r[pair_i], r[pair_j]
        dx = xi - xj
        dy = yi - yj
        for k_p in range(num_pairs):
            i = pair_i[k_p]
            j = pair_j[k_p]
            # derivative w.r.t x_i: 2*(xi - xj)
            # derivative w.r.t x_j: -2*(xi - xj)
            # derivative w.r.t y_i: 2*(yi - yj)
            # derivative w.r.t y_j: -2*(yi - yj)
            # derivative w.r.t r_i: -2*(ri + rj)
            # derivative w.r.t r_j: -2*(ri + rj)
            J[k_p, i] = 2 * dx[k_p]
            J[k_p, j] = -2 * dx[k_p]
            J[k_p, n + i] = 2 * dy[k_p]
            J[k_p, n + j] = -2 * dy[k_p]
            s = ri[k_p] + rj[k_p]
            J[k_p, 2*n + i] = -2 * s
            J[k_p, 2*n + j] = -2 * s
        return J

    constraints = [
        {'type': 'ineq', 'fun': boundary_constr, 'jac': boundary_jac},
        {'type': 'ineq', 'fun': overlap_constr, 'jac': overlap_jac}
    ]

    best_centers = None
    best_radii = None
    best_score = -1.0

    inits = generate_initials(n)

    for init_centers, init_radii in inits:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
        
        # Ensure feasible starting point
        init_centers, init_radii = make_valid(init_centers, init_radii)
        x0 = np.concatenate([init_centers[:, 0], init_centers[:, 1], init_radii])

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_x = res.x[:n]
                c_y = res.x[n:2*n]
                rads = res.x[2*n:]
                centers = np.column_stack([c_x, c_y])
                centers, rads = make_valid(centers, rads)
                score = np.sum(rads)
                if score > best_score:
                    best_score = score
                    best_centers = centers
                    best_radii = rads
        except Exception:
            pass

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
