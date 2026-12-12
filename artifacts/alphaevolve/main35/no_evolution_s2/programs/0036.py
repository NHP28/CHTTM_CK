"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Define objective: maximize sum of radii -> minimize negative sum of radii
    def objective(x):
        # x is array of shape (3n,) -> [x0, y0, r0, x1, y1, r1, ...]
        radii = x[2::3]
        return -np.sum(radii)

    # Constraints
    def get_constraints(n):
        cons = []
        # 1. Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            idx_x = 3 * i
            idx_y = 3 * i + 1
            idx_r = 3 * i + 2
            
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, ii=i: x[3*ii] - x[3*ii+2]})
            # 1 - r_i - x_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, ii=i: 1.0 - x[3*ii+2] - x[3*ii]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, ii=i: x[3*ii+1] - x[3*ii+2]})
            # 1 - r_i - y_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, ii=i: 1.0 - x[3*ii+2] - x[3*ii+1]})
            # r_i >= 1e-5
            cons.append({'type': 'ineq', 'fun': lambda x, ii=i: x[3*ii+2] - 1e-5})

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, ii=i, jj=j: np.sqrt((x[3*ii] - x[3*jj])**2 + (x[3*ii+1] - x[3*jj+1])**2) - (x[3*ii+2] + x[3*jj+2])
                })
        return cons

    constraints = get_constraints(n)

    # Generate various initial guesses
    def get_initial_guesses(n):
        guesses = []
        
        # Guess 1: Regular grid with smaller radii
        k = int(np.ceil(np.sqrt(n)))
        r_grid = 0.4 / k
        coords = []
        for i in range(k):
            for j in range(k):
                if len(coords) < n:
                    coords.append([(i + 0.5) / k, (j + 0.5) / k, r_grid])
        guesses.append(np.array(coords).flatten())
        
        # Guess 2: Hexagonal-like or staggered rows
        coords = []
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        r_hex = 0.4 / max(rows, cols)
        idx = 0
        for i in range(rows):
            offset = 0.5 * r_hex if i % 2 == 1 else 0.0
            for j in range(cols):
                if idx < n:
                    x_pos = min(max(offset + (j + 0.5) * (1.0 / cols), r_hex), 1.0 - r_hex)
                    y_pos = min(max((i + 0.5) * (1.0 / rows), r_hex), 1.0 - r_hex)
                    coords.append([x_pos, y_pos, r_hex])
                    idx += 1
        guesses.append(np.array(coords).flatten())
        
        # Guess 3: Random valid packing with small radii
        np.random.seed(42)
        r_rand = 0.05
        coords = []
        for _ in range(n):
            while True:
                x = np.random.uniform(r_rand, 1.0 - r_rand)
                y = np.random.uniform(r_rand, 1.0 - r_rand)
                # check overlap with existing
                ok = True
                for c in coords:
                    if np.hypot(c[0] - x, c[1] - y) < 2 * r_rand:
                        ok = False
                        break
                if ok or len(coords) == 0:
                    coords.append([x, y, r_rand])
                    break
        guesses.append(np.array(coords).flatten())
        
        return guesses

    best_score = -1.0
    best_packing = None

    # Bounds for x, y, r
    bounds = []
    for _ in range(n):
        bounds.extend([(0.0, 1.0), (0.0, 1.0), (0.001, 0.5)])

    guesses = get_initial_guesses(n)
    
    # Also add some perturbed versions of best or random restarts if time permits
    for idx, x0 in enumerate(guesses):
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints, 
                           options={'maxiter': 200, 'ftol': 1e-6})
            if res.success:
                score = -res.fun
                if score > best_score:
                    best_score = score
                    best_packing = res.x
        except Exception:
            pass

    # Fallback to the first guess if optimization failed completely
    if best_packing is None:
        best_packing = guesses[0]

    # Extract centers and radii
    centers = np.zeros((n, 2))
    radii = np.zeros(n)
    for i in range(n):
        centers[i, 0] = best_packing[3*i]
        centers[i, 1] = best_packing[3*i+1]
        radii[i] = best_packing[3*i+2]

    # Safety check and final adjustment to ensure absolute validity within tolerance
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
    
    # Resolve any tiny overlap violations by slightly shrinking radii
    for _ in range(5):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                rad_sum = radii[i] + radii[j]
                if dist < rad_sum:
                    excess = (rad_sum - dist) / 2.0 + 1e-8
                    radii[i] = max(1e-5, radii[i] - excess)
                    radii[j] = max(1e-5, radii[j] - excess)
                    changed = True
        if not changed:
            break

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
