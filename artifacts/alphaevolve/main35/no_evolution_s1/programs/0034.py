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

    def get_constraints(n):
        cons = []
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        for i in range(n):
            cons.append({
                'type': 'ineq',
                'fun': lambda v, i=i: v[2*n + i] - v[i] if False else v[2*n + i] - v[i], # x_i - r_i >= 0
                'jac': lambda v, i=i: np.array([-1.0 if j == i else (1.0 if j == 2*n + i else 0.0) for j in range(3*n)])
            })
            cons.append({
                'type': 'ineq',
                'fun': lambda v, i=i: 1.0 - v[i] - v[2*n + i], # 1 - x_i - r_i >= 0
                'jac': lambda v, i=i: np.array([-1.0 if j == i else (-1.0 if j == 2*n + i else 0.0) for j in range(3*n)])
            })
            cons.append({
                'type': 'ineq',
                'fun': lambda v, i=i: v[2*n + n + i] - v[n + i], # y_i - r_i >= 0
                'jac': lambda v, i=i: np.array([-1.0 if j == n + i else (1.0 if j == 2*n + n + i else 0.0) for j in range(3*n)])
            })
            cons.append({
                'type': 'ineq',
                'fun': lambda v, i=i: 1.0 - v[n + i] - v[2*n + n + i], # 1 - y_i - r_i >= 0
                'jac': lambda v, i=i: np.array([-1.0 if j == n + i else (-1.0 if j == 2*n + n + i else 0.0) for j in range(3*n)])
            })
        
        # Non-overlap constraints: dist(c_i, c_j)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def overlap_fun(v, i=i, j=j):
                    dx = v[i] - v[j]
                    dy = v[n + i] - v[n + j]
                    ri = v[2*n + i]
                    rj = v[2*n + j]
                    return dx*dx + dy*dy - (ri + rj)**2

                def overlap_jac(v, i=i, j=j):
                    dx = v[i] - v[j]
                    dy = v[n + i] - v[n + j]
                    ri = v[2*n + i]
                    rj = v[2*n + j]
                    grad = np.zeros(3*n)
                    grad[i] = 2 * dx
                    grad[j] = -2 * dx
                    grad[n + i] = 2 * dy
                    grad[n + j] = -2 * dy
                    grad[2*n + i] = -2 * (ri + rj)
                    grad[2*n + j] = -2 * (ri + rj)
                    return grad

                cons.append({'type': 'ineq', 'fun': overlap_fun, 'jac': overlap_jac})
        return cons

    def make_valid(centers, radii):
        # Scale down radii slightly and push inside bounds if needed
        n_c = len(radii)
        for _ in range(50):
            valid = True
            for i in range(n_c):
                r = radii[i]
                if centers[i, 0] - r < 0 or centers[i, 0] + r > 1 or centers[i, 1] - r < 0 or centers[i, 1] + r > 1:
                    valid = False
                for j in range(i + 1, n_c):
                    if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-12:
                        valid = False
            if valid:
                break
            radii *= 0.99
        # Final strict clamping
        for i in range(n_c):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)
        return centers, radii

    # Generate initial guesses
    guesses = []
    
    # Guess 1: Hexagonal-like / grid with varied radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    xs = np.linspace(r_base, 1 - r_base, k)
    ys = np.linspace(r_base, 1 - r_base, k)
    grid_coords = []
    for x in xs:
        for y in ys:
            grid_coords.append([x, y])
    grid_coords = np.array(grid_coords[:n])
    
    # Assign larger radii to corners/edges
    radii_guess1 = np.zeros(n)
    for i in range(n):
        dist_center = np.linalg.norm(grid_coords[i] - np.array([0.5, 0.5]))
        radii_guess1[i] = max(0.02, r_base * (1.2 - 0.5 * dist_center))
    guesses.append((grid_coords, radii_guess1))

    # Guess 2: Random diverse layout
    np.random.seed(42)
    for _ in range(5):
        c = np.random.uniform(0.1, 0.9, size=(n, 2))
        rad = np.random.uniform(0.03, 0.1, size=n)
        guesses.append((c, rad))

    best_score = -1.0
    best_packing = None

    constraints = get_constraints(n)
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

    for c_init, r_init in guesses:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        
        # Ensure initial guess is valid before optimize
        c_init, r_init = make_valid(c_init.copy(), r_init.copy())
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])
        
        # Objective: maximize sum of radii -> minimize negative sum of radii
        obj = lambda v: -np.sum(v[2*n:])
        obj_jac = lambda v: np.array([0.0]*2*n + [-1.0]*n)

        try:
            res = minimize(obj, x0, method='SLSQP', jac=obj_jac, constraints=constraints, bounds=bounds,
                           options={'maxiter': 200, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                score = -res.fun
                c_opt = np.column_stack([res.x[:n], res.x[n:2*n]])
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt, r_opt)
        except Exception:
            pass

    if best_packing is None:
        best_packing = make_valid(grid_coords, np.full(n, r_base * 0.9))

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
