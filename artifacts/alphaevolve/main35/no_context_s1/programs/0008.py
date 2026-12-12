"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    np.random.seed(42)

    best_centers = None
    best_radii = None
    best_score = -1.0

    def objective(x):
        radii = x[2*n:]
        return -np.sum(radii)

    def get_constraints(n):
        cons = []
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n+i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n+i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n+i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n+i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n+i] - 0.005})
            
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n+i] + x[2*n+j])
                })
        return cons

    constraints = get_constraints(n)

    guesses = []
    
    # 1. Grid-based guess
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / (k + 0.5)
    centers_grid = []
    for i in range(k):
        for j in range(k):
            if len(centers_grid) < n:
                centers_grid.append([(i + 0.75) / (k + 0.5), (j + 0.75) / (k + 0.5)])
    centers_grid = np.array(centers_grid)
    radii_grid = np.full(n, r_init * 0.95)
    guesses.append(np.hstack([centers_grid.flatten(), radii_grid]))

    # 2. Hexagonal / offset grid guess
    centers_hex = []
    for i in range(k):
        for j in range(k):
            if len(centers_hex) < n:
                offset = 0.25 if j % 2 == 1 else 0.0
                centers_hex.append([(i + 0.5 + offset) / (k + 0.5), (j + 0.5) / (k + 0.5)])
    centers_hex = np.array(centers_hex)
    centers_hex = np.clip(centers_hex, r_init, 1 - r_init)
    guesses.append(np.hstack([centers_hex.flatten(), radii_grid]))

    for x0 in guesses:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints, 
                           options={'maxiter': 150, 'ftol': 1e-6})
            if res.success or res.status in [0, 4]:
                x_opt = res.x
                c_opt = x_opt[:2*n].reshape(n, 2)
                r_opt = x_opt[2*n:]
                
                valid = True
                if np.any(r_opt <= 0):
                    valid = False
                if np.any(c_opt - r_opt < -1e-9) or np.any(c_opt + r_opt > 1.0 + 1e-9):
                    valid = False
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.linalg.norm(c_opt[i] - c_opt[j])
                        if dist < (r_opt[i] + r_opt[j] - 1e-9):
                            valid = False
                            break
                    if not valid:
                        break
                
                if valid:
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            continue

    if best_centers is not None:
        return best_centers, best_radii

    # Fallback to safe grid if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / (k + 0.5)
    centers = np.array([[(i + 0.7) / (k + 0.5), (j + 0.7) / (k + 0.5)] for i in range(k) for j in range(k)][:n])
    centers = np.clip(centers, r, 1 - r)
    radii = np.full(n, r * 0.95)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
