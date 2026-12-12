"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Initialize with a random valid arrangement of small circles
    np.random.seed(42)
    radii = np.full(n, 0.05)
    
    # Place within [0.1, 0.9] to avoid boundary issues initially
    centers = np.random.uniform(0.2, 0.8, size=(n, 2))
    
    # Iterative physics / optimization to maximize radii while avoiding overlaps and boundaries
    # We can alternate between pushing circles apart / away from walls and growing radii.
    
    dt = 0.01
    steps = int(min(time_budget * 250, 1500))
    
    for step in range(steps):
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        # Compute forces
        fx = np.zeros(n)
        fy = np.zeros(n)
        
        # Boundary forces
        for i in range(n):
            r = radii[i]
            x, y = centers[i]
            if x < r: fx[i] += (r - x)
            if x > 1 - r: fx[i] -= (x - (1 - r))
            if y < r: fy[i] += (r - y)
            if y > 1 - r: fy[i] -= (y - (1 - r))
            
        # Pairwise forces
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
                    
        centers[:, 0] += fx * 0.5
        centers[:, 1] += fy * 0.5
        
        # Grow radii slightly
        radii *= 1.003
        
        # Clip centers to valid bounds
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)

    # Final fine-tuning using scipy minimize to maximize sum of radii
    def objective(x_r):
        # x_r contains [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        cs = x_r[:2*n].reshape((n, 2))
        rs = x_r[2*n:]
        return -np.sum(rs)

    x0 = np.concatenate([centers.flatten(), radii])
    
    bounds = []
    for i in range(n):
        bounds.append((0, 1)) # x
        bounds.append((0, 1)) # y
    for i in range(n):
        bounds.append((1e-5, 0.5)) # r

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

    remaining_time = time_budget - (time.perf_counter() - start_time) - 0.2
    if remaining_time > 0.2:
        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': 100, 'ftol': 1e-4, 'disp': False})
            if res.success or res.fun < -np.sum(radii):
                centers = res.x[:2*n].reshape((n, 2))
                radii = res.x[2*n:]
        except Exception:
            pass

    # Ensure absolute validity with strict tolerance
    for i in range(n):
        r = radii[i]
        centers[i, 0] = np.clip(centers[i, 0], r + 1e-8, 1 - r - 1e-8)
        centers[i, 1] = np.clip(centers[i, 1], r + 1e-8, 1 - r - 1e-8)

    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            min_dist = radii[i] + radii[j]
            if dist < min_dist:
                radii[i] *= (dist / min_dist) * 0.999
                radii[j] *= (dist / min_dist) * 0.999

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
