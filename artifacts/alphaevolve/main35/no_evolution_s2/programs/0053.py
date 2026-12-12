"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse initial guesses to explore the search space
    best_packing = None
    best_score = -1.0
    
    def is_valid(c, r):
        # Check boundary
        if np.any(c - r < -1e-9) or np.any(c + r > 1.0 + 1e-9):
            return False
        # Check overlaps
        diff = c[:, None, :] - c[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_dist = np.min(dist - (r[:, None] + r[None, :]))
        if min_dist < -1e-9:
            return False
        return True

    def make_valid_and_score(c, r):
        # Clip to box
        r = np.clip(r, 1e-5, 0.5)
        c[:, 0] = np.clip(c[:, 0], r, 1.0 - r)
        c[:, 1] = np.clip(c[:, 1], r, 1.0 - r)
        
        # Iteratively push apart overlaps and adjust radii
        for _ in range(50):
            # Boundary adjustment
            r = np.minimum(r, c[:, 0])
            r = np.minimum(r, 1.0 - c[:, 0])
            r = np.minimum(r, c[:, 1])
            r = np.minimum(r, 1.0 - c[:, 1])
            
            # Overlap adjustment
            diff = c[:, None, :] - c[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-14
            np.fill_diagonal(dist, np.inf)
            sum_r = r[:, None] + r[None, :]
            violation = sum_r - dist
            # Find max violation per pair
            mask = violation > 0
            if not np.any(mask):
                break
            # Push apart slightly
            for i in range(n):
                for j in range(i + 1, n):
                    if violation[i, j] > 0:
                        d = dist[i, j]
                        dir_vec = diff[i, j] / d
                        shift = violation[i, j] * 0.5
                        c[i] += dir_vec * shift
                        c[j] -= dir_vec * shift
            c[:, 0] = np.clip(c[:, 0], r, 1.0 - r)
            c[:, 1] = np.clip(c[:, 1], r, 1.0 - r)

        # Final shrink to guarantee strict validity
        for _ in range(10):
            r = np.minimum(r, c[:, 0])
            r = np.minimum(r, 1.0 - c[:, 0])
            r = np.minimum(r, c[:, 1])
            r = np.minimum(r, 1.0 - c[:, 1])
            diff = c[:, None, :] - c[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            sum_r = r[:, None] + r[None, :]
            viol = sum_r - dist
            max_viol = np.max(viol)
            if max_viol <= 0:
                break
            r *= 0.999

        score = np.sum(r)
        return c, r, score

    # Strategy 1: Hexagonal-like / perturbed grid with varied radii
    np.random.seed(42)
    k = int(np.ceil(np.sqrt(n)))
    
    candidates = []
    
    # Grid initialization
    xs = np.linspace(0.1, 0.9, k)
    ys = np.linspace(0.1, 0.9, k)
    xx, yy = np.meshgrid(xs, ys)
    c_grid = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    if len(c_grid) < n:
        extra = np.random.uniform(0.2, 0.8, (n - len(c_grid), 2))
        c_grid = np.vstack([c_grid, extra])
    r_grid = np.ones(n) * 0.08
    candidates.append((c_grid, r_grid))

    # Random restarts with potential larger corners/edges
    for seed in range(10):
        rng = np.random.RandomState(seed)
        c_rand = rng.uniform(0.15, 0.85, (n, 2))
        # Make some circles larger (e.g. corners)
        r_rand = rng.uniform(0.05, 0.12, n)
        # Put some near boundaries
        for i in range(min(4, n)):
            if i == 0: c_rand[i] = [r_rand[i], r_rand[i]]
            elif i == 1: c_rand[i] = [1-r_rand[i], r_rand[i]]
            elif i == 2: c_rand[i] = [r_rand[i], 1-r_rand[i]]
            elif i == 3: c_rand[i] = [1-r_rand[i], 1-r_rand[i]]
        candidates.append((c_rand, r_rand))

    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        # Optimization using SLSQP
        # State vector x: [c_0_x, c_0_y, r_0, c_1_x, c_1_y, r_1, ...]
        x0 = np.column_stack([c_init, r_init]).ravel()
        
        def objective(x):
            return -np.sum(x[2::3])  # Maximize sum of radii

        # Constraints
        constraints = []
        
        # 1. Boundary constraints: r <= c_x <= 1-r => c_x - r >= 0, 1 - r - c_x >= 0
        def make_bound_con_1(i):
            return lambda x: x[3*i] - x[3*i+2]
        def make_bound_con_2(i):
            return lambda x: 1.0 - x[3*i+2] - x[3*i]
        def make_bound_con_3(i):
            return lambda x: x[3*i+1] - x[3*i+2]
        def make_bound_con_4(i):
            return lambda x: 1.0 - x[3*i+2] - x[3*i+1]
            
        for i in range(n):
            constraints.append({'type': 'ineq', 'fun': make_bound_con_1(i)})
            constraints.append({'type': 'ineq', 'fun': make_bound_con_2(i)})
            constraints.append({'type': 'ineq', 'fun': make_bound_con_3(i)})
            constraints.append({'type': 'ineq', 'fun': make_bound_con_4(i)})
            # Radius positivity
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: x[3*idx+2] - 1e-4})

        # 2. Pairwise distance constraints
        def make_dist_con(i, j):
            return lambda x: np.sqrt((x[3*i] - x[3*j])**2 + (x[3*i+1] - x[3*j+1])**2) - (x[3*i+2] + x[3*j+2])

        for i in range(n):
            for j in range(i + 1, n):
                constraints.append({'type': 'ineq', 'fun': make_dist_con(i, j)})

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints, 
                           options={'maxiter': 150, 'ftol': 1e-4})
            if res.success or res.nit > 0:
                x_opt = res.x
                c_opt = x_opt[0::3].reshape(n, 1) # wait, reshape correctly
                c_opt = np.column_stack([x_opt[0::3], x_opt[1::3]])
                r_opt = x_opt[2::3]
                
                c_v, r_v, score_v = make_valid_and_score(c_opt, r_opt)
                if score_v > best_score and is_valid(c_v, r_v):
                    best_score = score_v
                    best_packing = (c_v, r_v)
        except Exception:
            pass

    # Fallback to robust grid if optimization failed
    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r_val = 0.45 / (k + 1)
        c_fallback = np.array([[(i + 1) * 0.9 / (k + 1), (j + 1) * 0.9 / (k + 1)] 
                               for i in range(k) for j in range(k)][:n])
        r_fallback = np.full(n, r_val)
        best_packing = make_valid_and_score(c_fallback, r_fallback)[:2]

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
