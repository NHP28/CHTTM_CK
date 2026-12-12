"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_constraints(n):
        cons = []
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_constraint(i, j):
                    return {
                        'type': 'ineq',
                        'fun': lambda x: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n+i] + x[2*n+j]),
                        'jac': lambda x: get_overlap_jac(x, i, j, n)
                    }
                cons.append(make_overlap_constraint(i, j))
        
        # Boundary constraints
        for i in range(n):
            def make_bound_xmin(i):
                return {'type': 'ineq', 'fun': lambda x: x[2*i] - x[2*n+i], 'jac': lambda x: get_bound_jac(x, i, n, 0)}
            def make_bound_xmax(i):
                return {'type': 'ineq', 'fun': lambda x: 1.0 - x[2*i] - x[2*n+i], 'jac': lambda x: get_bound_jac(x, i, n, 1)}
            def make_bound_ymin(i):
                return {'type': 'ineq', 'fun': lambda x: x[2*i+1] - x[2*n+i], 'jac': lambda x: get_bound_jac(x, i, n, 2)}
            def make_bound_ymax(i):
                return {'type': 'ineq', 'fun': lambda x: 1.0 - x[2*i+1] - x[2*n+i], 'jac': lambda x: get_bound_jac(x, i, n, 3)}
            cons.extend([make_bound_xmin(i), make_bound_xmax(i), make_bound_ymin(i), make_bound_ymax(i)])
        return cons

    def get_overlap_jac(x, i, j, n):
        jac = np.zeros(3 * n)
        xi, yi = x[2*i], x[2*i+1]
        xj, yj = x[2*j], x[2*j+1]
        ri, rj = x[2*n+i], x[2*n+j]
        dx, dy = xi - xj, yi - yj
        dist = np.sqrt(dx*dx + dy*dy)
        if dist < 1e-12:
            dist = 1e-12
        dx_dist = dx / dist
        dy_dist = dy / dist
        
        jac[2*i] = dx_dist
        jac[2*i+1] = dy_dist
        jac[2*j] = -dx_dist
        jac[2*j+1] = -dy_dist
        jac[2*n+i] = -1.0
        jac[2*n+j] = -1.0
        return jac

    def get_bound_jac(x, i, n, btype):
        jac = np.zeros(3 * n)
        if btype == 0: # x >= r
            jac[2*i] = 1.0
            jac[2*n+i] = -1.0
        elif btype == 1: # 1 - x >= r
            jac[2*i] = -1.0
            jac[2*n+i] = -1.0
        elif btype == 2: # y >= r
            jac[2*i+1] = 1.0
            jac[2*n+i] = -1.0
        elif btype == 3: # 1 - y >= r
            jac[2*i+1] = -1.0
            jac[2*n+i] = -1.0
        return jac

    def make_valid(centers, radii, n):
        # Scale down radii iteratively or project to satisfy all constraints exactly
        for _ in range(50):
            changed = False
            # Boundaries
            for i in range(n):
                rx, ry = radii[i], radii[i]
                max_r = min(centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                if radii[i] > max_r:
                    radii[i] = max_r * 0.999999
                    changed = True
            # Overlaps
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if d < req:
                        factor = d / req * 0.999999
                        radii[i] *= factor
                        radii[j] *= factor
                        changed = True
            if not changed:
                break
        return centers, radii

    # Generate initial candidates
    candidates = []

    # Candidate 1: Hexagonal-ish lattice
    if n == 26:
        # Custom hand-crafted layout for 26
        # Let's create a good mixture of varied radii
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, (n, 2))
        radii = np.full(n, 0.08)
    else:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)

    candidates.append((centers, radii))

    # Candidate 2: Perturbed grid with random radii
    np.random.seed(1337)
    k = int(np.ceil(np.sqrt(n)))
    r = 0.4 / k
    c2 = []
    for i in range(k):
        for j in range(k):
            if len(c2) < n:
                c2.append([(i + 0.5 + np.random.uniform(-0.1, 0.1)) / k, (j + 0.5 + np.random.uniform(-0.1, 0.1)) / k])
    centers2 = np.clip(np.array(c2), 0.1, 0.9)
    radii2 = np.random.uniform(0.04, 0.12, n)
    candidates.append((centers2, radii2))

    # Candidate 3: Concentric/layered approach
    centers3 = np.zeros((n, 2))
    radii3 = np.zeros(n)
    # Corners get larger circles
    corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
    for i in range(min(4, n)):
        centers3[i] = corners[i]
        radii3[i] = 0.12
    # Rest random interior
    for i in range(4, n):
        centers3[i] = [np.random.uniform(0.25, 0.75), np.random.uniform(0.25, 0.75)]
        radii3[i] = 0.06
    candidates.append((centers3, radii3))

    best_score = -1.0
    best_packing = None

    cons = get_constraints(n)
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.4)] * n

    for centers, radii in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        
        centers, radii = make_valid(centers, radii, n)
        x0 = np.concatenate([centers.flatten(), radii])
        
        objective = lambda x: -np.sum(x[2*n:])
        jac_obj = lambda x: np.concatenate([np.zeros(2*n), -np.ones(n)])

        try:
            res = minimize(objective, x0, method='SLSQP', jac=jac_obj, constraints=cons, bounds=bounds,
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cur_centers = res.x[:2*n].reshape(n, 2)
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = make_valid(cur_centers, cur_radii, n)
                score = np.sum(cur_radii)
                if score > best_score:
                    best_score = score
                    best_packing = (cur_centers.copy(), cur_radii.copy())
        except Exception:
            pass

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
