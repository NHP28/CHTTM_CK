"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def objective(x):
        # x contains [x_0, y_0, r_0, ..., x_{n-1}, y_{n-1}, r_{n-1}]
        # We want to maximize sum of radii, so minimize negative sum of radii
        radii = x[2::3]
        return -np.sum(radii)
    
    def get_constraints():
        cons = []
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0, etc.
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[3*idx] - x[3*idx+2]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[3*idx] - x[3*idx+2]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[3*idx+1] - x[3*idx+2]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[3*idx+1] - x[3*idx+2]})
            # r_i >= 1e-4
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[3*idx+2] - 1e-4})
            
        # Distance constraints between all pairs: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.sqrt((x[3*i] - x[3*j])**2 + (x[3*i+1] - x[3*j+1])**2) - (x[3*i+2] + x[3*j+2])
                })
        return cons

    def make_valid(centers, radii):
        # Scale down radii slightly to ensure strict validity
        centers = np.clip(centers, 0.05, 0.95)
        for _ in range(50):
            valid = True
            # Check boundaries
            for i in range(n):
                r = radii[i]
                x, y = centers[i]
                if x - r < 0:
                    radii[i] = x * 0.99
                if 1 - x - r < 0:
                    radii[i] = (1 - x) * 0.99
                if y - r < 0:
                    radii[i] = y * 0.99
                if 1 - y - r < 0:
                    radii[i] = (1 - y) * 0.99
            # Check pairs
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        valid = False
                        factor = 0.99 * d / min_d
                        radii[i] *= factor
                        radii[j] *= factor
            if valid:
                break
        return centers, radii

    def generate_initial_guess(seed):
        rng = np.random.default_rng(seed)
        # Mix of sizes: some larger, some smaller
        centers = rng.uniform(0.15, 0.85, size=(n, 2))
        radii = rng.uniform(0.03, 0.12, size=(n,))
        
        # Place some specific structures: corners and edges if n allows
        if n >= 4:
            # Corners
            centers[0] = [0.15, 0.15]
            centers[1] = [0.85, 0.15]
            centers[2] = [0.15, 0.85]
            centers[3] = [0.85, 0.85]
            radii[0:4] = 0.12
        
        # Flatten
        x0 = np.empty(3 * n)
        for i in range(n):
            x0[3*i] = centers[i, 0]
            x0[3*i+1] = centers[i, 1]
            x0[3*i+2] = radii[i]
        return x0

    best_score = -1.0
    best_centers = None
    best_radii = None

    cons = get_constraints()
    
    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        x0 = generate_initial_guess(seed)
        seed += 1
        
        try:
            res = minimize(objective, x0, method='SLSQP', constraints=cons, 
                           options={'maxiter': 100, 'ftol': 1e-6}, tol=1e-6)
            if res.success or res.fun < 0:
                cur_centers = np.column_stack((res.x[0::3], res.x[1::3]))
                cur_radii = res.x[2::3]
                cur_centers, cur_radii = make_valid(cur_centers, cur_radii)
                score = np.sum(cur_radii)
                if score > best_score:
                    best_score = score
                    best_centers = cur_centers.copy()
                    best_radii = cur_radii.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid if optimization failed completely
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
