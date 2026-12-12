"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_candidate(seed):
        np.random.seed(seed)
        # Generate varied initial configurations
        # Idea: corners and edges get larger/medium circles, interior gets mix
        if seed % 3 == 0:
            # Hexagonal-ish layout
            xs = []
            ys = []
            rs = []
            rows = int(np.ceil(np.sqrt(n)))
            dx = 1.0 / (rows + 1)
            for i in range(rows):
                for j in range(rows):
                    if len(xs) >= n:
                        break
                    x = (i + 1) * dx + (0.5 * dx if j % 2 == 1 else 0)
                    y = (j + 1) * dx
                    if x > 0 and x < 1 and y > 0 and y < 1:
                        xs.append(x)
                        ys.append(y)
                        rs.append(dx * 0.45)
            while len(xs) < n:
                xs.append(np.random.uniform(0.2, 0.8))
                ys.append(np.random.uniform(0.2, 0.8))
                rs.append(0.05)
            centers = np.column_stack((xs[:n], ys[:n]))
            radii = np.array(rs[:n])
        elif seed % 3 == 1:
            # Concentric / random diverse radii
            centers = np.random.uniform(0.15, 0.85, size=(n, 2))
            radii = np.random.uniform(0.04, 0.12, size=n)
        else:
            # Fixed corner bias + random
            centers = np.zeros((n, 2))
            radii = np.zeros(n)
            # Corners
            corners = [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.5, 0.5], [0.5, 0.1], [0.5, 0.9], [0.1, 0.5], [0.9, 0.5]]
            for i in range(min(n, len(corners))):
                centers[i] = corners[i]
                radii[i] = 0.08
            for i in range(len(corners), n):
                centers[i] = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
                radii[i] = 0.05

        # Clip centers and radii to be valid initially
        for i in range(n):
            radii[i] = np.clip(radii[i], 0.01, 0.4)
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        
        return centers, radii

    def make_valid(centers, radii):
        # Shrink/adjust to strictly satisfy constraints
        n_c = len(radii)
        for _ in range(5):
            for i in range(n_c):
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for i in range(n_c):
                for j in range(i + 1, n_c):
                    d = np.linalg.norm(centers[i] - centers[j])
                    r_sum = radii[i] + radii[j]
                    if d < r_sum:
                        if d > 1e-12:
                            factor = d / r_sum
                            radii[i] *= factor * 0.999
                            radii[j] *= factor * 0.999
                        else:
                            radii[i] *= 0.9
                            radii[j] *= 0.9
        return centers, np.maximum(radii, 1e-6)

    best_centers, best_radii = generate_candidate(0)
    best_score = np.sum(best_radii)

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        seed += 1
        centers_init, radii_init = generate_candidate(seed)
        
        # We pack variables as [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n + i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n + i]})
            # r_i >= 0.01
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.01})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                constraints.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.hypot(x[2*i] - x[2*j], x[2*i+1] - x[2*j+1]) - (x[2*n + i] + x[2*n + j])
                })

        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.01, 0.5)) # r

        try:
            res = minimize(objective, x0, method='SLSQP', jac=obj_grad, constraints=constraints, bounds=bounds,
                           options={'maxiter': 60, 'ftol': 1e-5})
            if res.success or res.fun < -best_score:
                cand_centers = res.x[:2*n].reshape((n, 2))
                cand_radii = res.x[2*n:]
                cand_centers, cand_radii = make_valid(cand_centers, cand_radii)
                score = np.sum(cand_radii)
                if score > best_score:
                    best_score = score
                    best_centers = cand_centers
                    best_radii = cand_radii
        except Exception:
            pass

    # Final polish / validity check
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
