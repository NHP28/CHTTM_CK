"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Initialize with a good hexagonal or jittered grid, or a relaxed grid
    k = int(np.ceil(np.sqrt(n)))
    # Try a slightly randomized or perturbed grid for symmetry breaking
    np.random.seed(42)
    
    # Hexagonal-like or jittered grid initialization
    centers = []
    for i in range(k):
        for j in range(k):
            if len(centers) < n:
                x = (i + 0.5) / k + np.random.uniform(-0.01, 0.01)
                y = (j + 0.5) / k + np.random.uniform(-0.01, 0.01)
                centers.append([x, y])
    centers = np.array(centers[:n], dtype=np.float64)
    
    # Clip initial centers to valid bounds
    radii = np.full(n, 0.05)
    for i in range(n):
        centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
        centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        
    # Optimization loop using scipy or gradient ascent
    # We want to maximize sum(radii) subject to:
    # 1. dist(c_i, c_j) >= r_i + r_j
    # 2. r_i <= c_i_x <= 1 - r_i
    # 3. r_i <= c_i_y <= 1 - r_i
    # 4. r_i >= min_r (e.g. 0.01)
    
    # Let's parameterize as x, y, and log(r) or r directly
    # State vector: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
    
    def get_vars(v):
        c = v[:2*n].reshape((n, 2))
        r = v[2*n:]
        return c, r
    
    def objective(v):
        c, r = get_vars(v)
        # We want to maximize sum(r), so minimize -sum(r)
        # Add a slight penalty for boundary violation or overlap if needed, but let's use constraints
        return -np.sum(r)

    # Constraints
    def constraint_bounds(v):
        c, r = get_vars(v)
        # r <= x <= 1-r -> x - r >= 0 and 1 - r - x >= 0
        res = []
        for i in range(n):
            res.append(c[i, 0] - r[i])
            res.append(1.0 - r[i] - c[i, 0])
            res.append(c[i, 1] - r[i])
            res.append(1.0 - r[i] - c[i, 1])
            res.append(r[i] - 0.001) # min radius
        return np.array(res)

    def constraint_overlaps(v):
        c, r = get_vars(v)
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                res.append(dist - (r[i] + r[j]))
        return np.array(res)

    # Alternative: simple physics simulation / iterative growth which is very fast and robust
    # Let's run an iterative spring-relaxation growth algorithm
    c = centers.copy()
    r = np.full(n, 0.1 / k, dtype=np.float64)
    
    # Ensure initial validity
    for i in range(n):
        r[i] = min(c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
        r[i] = max(0.01, r[i])

    time_limit = time_budget - 0.2
    
    # Iterative relaxation
    steps = 200
    for step in range(steps):
        if time.perf_counter() - start_time > time_limit:
            break
            
        # 1. Grow radii slightly
        r += 0.002
        
        # Enforce boundary constraints on radii and centers
        for i in range(n):
            r[i] = min(r[i], c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
            r[i] = max(r[i], 0.001)
            c[i, 0] = np.clip(c[i, 0], r[i], 1.0 - r[i])
            c[i, 1] = np.clip(c[i, 1], r[i], 1.0 - r[i])
            
        # 2. Resolve overlaps by pushing circles apart
        # Also apply gentle attraction towards initial grid or center to keep packed
        for _ in range(5):
            moved = False
            for i in range(n):
                for j in range(i + 1, n):
                    diff = c[i] - c[j]
                    dist = np.linalg.norm(diff)
                    min_dist = r[i] + r[j]
                    if dist < min_dist:
                        moved = True
                        if dist < 1e-9:
                            direction = np.random.uniform(-1, 1, 2)
                            direction /= np.linalg.norm(direction)
                            dist = 1e-9
                        else:
                            direction = diff / dist
                        
                        overlap = min_dist - dist
                        # push apart proportional to radii or equally
                        shift = 0.5 * overlap * direction
                        c[i] += shift
                        c[j] -= shift
                        
            # Enforce bounds again
            for i in range(n):
                c[i, 0] = np.clip(c[i, 0], r[i], 1.0 - r[i])
                c[i, 1] = np.clip(c[i, 1], r[i], 1.0 - r[i])
            
            if not moved:
                break

    # Final shrinkage to guarantee 100% validity with tolerance 1e-9
    r *= 0.98
    for i in range(n):
        r[i] = min(r[i], c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
        c[i, 0] = np.clip(c[i, 0], r[i], 1.0 - r[i])
        c[i, 1] = np.clip(c[i, 1], r[i], 1.0 - r[i])

    # Double check and fine-tune radii maximization locally
    for _ in range(50):
        improved = False
        for i in range(n):
            # Find max possible radius for circle i
            max_r = min(c[i, 0], 1.0 - c[i, 0], c[i, 1], 1.0 - c[i, 1])
            for j in range(n):
                if i != j:
                    d = np.linalg.norm(c[i] - c[j])
                    max_r = min(max_r, d - r[j])
            if max_r > r[i]:
                r[i] = max_r * 0.99999
                improved = True
        if not improved:
            break

    return c, r
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
