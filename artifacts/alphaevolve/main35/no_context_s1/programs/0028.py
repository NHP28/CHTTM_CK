"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers = None
    best_radii = None
    max_sum_r = -1.0
    
    # Try multiple random restarts to escape local optima
    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.7:
        seed += 1
        np.random.seed(seed + 100)
        
        # Initialize radii and centers with slightly varied initial radii
        radii = np.full(n, 0.03 + 0.02 * np.random.rand())
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        
        # Physics relaxation with more steps and gentle growth
        steps = 600
        for step in range(steps):
            if time.perf_counter() - start_time > time_budget * 0.75:
                break
                
            fx = np.zeros(n)
            fy = np.zeros(n)
            
            for i in range(n):
                r = radii[i]
                x, y = centers[i]
                if x < r: fx[i] += (r - x)
                if x > 1 - r: fx[i] -= (x - (1 - r))
                if y < r: fy[i] += (r - y)
                if y > 1 - r: fy[i] -= (y - (1 - r))
                
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        overlap = min_dist - dist
                        if dist > 1e-6:
                            direction = diff / dist
                        else:
                            direction = np.array([1.0, 0.0])
                        fx[i] += direction[0] * overlap * 0.5
                        fy[i] += direction[1] * overlap * 0.5
                        fx[j] -= direction[0] * overlap * 0.5
                        fy[j] -= direction[1] * overlap * 0.5
                        
            centers[:, 0] += fx * 0.4
            centers[:, 1] += fy * 0.4
            
            radii *= 1.003
            
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)

        # Refine using SLSQP if time permits
        if time.perf_counter() - start_time < time_budget * 0.88:
            def objective(x_r):
                rs = x_r[2*n:]
                return -np.sum(rs)

            x0 = np.concatenate([centers.flatten(), radii])
            
            bounds = []
            for i in range(2*n):
                bounds.append((0, 1))
            for i in range(n):
                bounds.append((1e-4, 0.5))

            def constraint_bounds(x_r):
                cs = x_r[:2*n].reshape((n, 2))
                rs = x_r[2*n:]
                res = []
                for i in range(n):
                    res.append(cs[i, 0] - rs[i])
                    res.append((1 - rs[i]) - cs[i, 0])
                    res.append(cs[i, 1] - rs[i])
                    res.append((1 - rs[i]) - cs[i, 1])
                return np.array(res)

            def constraint_pairs(x_r):
                cs = x_r[:2*n].reshape((n, 2))
                rs = x_r[2*n:]
                res = []
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.linalg.norm(cs[i] - cs[j])
                        res.append(dist - (rs[i] + rs[j]))
                return np.array(res)

            cons = [
                {'type': 'ineq', 'fun': constraint_bounds},
                {'type': 'ineq', 'fun': constraint_pairs}
            ]

            try:
                res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                               options={'maxiter': 120, 'ftol': 1e-5, 'disp': False})
                if res.success or res.fun < -np.sum(radii):
                    centers = res.x[:2*n].reshape((n, 2))
                    radii = res.x[2*n:]
            except Exception:
                pass

        current_sum = np.sum(radii)
        if current_sum > max_sum_r:
            max_sum_r = current_sum
            best_centers = centers.copy()
            best_radii = radii.copy()
            
        if seed >= 8 and time_budget < 2.0:
            break

    if best_centers is not None:
        centers, radii = best_centers, best_radii
    else:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)

    # Ensure absolute validity with strict tolerance
    for i in range(n):
        r = radii[i]
        centers[i, 0] = np.clip(centers[i, 0], r + 1e-7, 1 - r - 1e-7)
        centers[i, 1] = np.clip(centers[i, 1], r + 1e-7, 1 - r - 1e-7)

    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            min_dist = radii[i] + radii[j]
            if dist < min_dist:
                scale = (dist / min_dist) * 0.9999
                radii[i] *= scale
                radii[j] *= scale

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
