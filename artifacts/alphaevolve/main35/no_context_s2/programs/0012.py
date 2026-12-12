"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers = None
    best_radii = None
    best_score = -1.0
    
    # Generate multiple initializations (hexagonal and square grid variants with jitter)
    inits = []
    
    # 1. Square grid
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / k
    xx, yy = np.meshgrid(np.linspace(r_init, 1-r_init, k), np.linspace(r_init, 1-r_init, k))
    centers_sq = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    inits.append(centers_sq)
    
    # 2. Hexagonal-like staggered rows
    centers_hex = []
    row = 0
    y = r_init
    while len(centers_hex) < n and y <= 1.0 - r_init:
        x_offset = (r_init * np.sqrt(3)) * (row % 2) / 2
        x = r_init + x_offset
        while len(centers_hex) < n and x <= 1.0 - r_init:
            centers_hex.append([x, y])
            x += r_init * np.sqrt(3)
        y += r_init * 1.5
        row += 1
    if len(centers_hex) == n:
        inits.append(np.array(centers_hex))
        
    # Add random jittered versions
    rng = np.random.default_rng(42)
    for _ in range(5):
        base = inits[0] if len(inits) > 0 else centers_sq
        jittered = base + rng.uniform(-0.01, 0.01, base.shape)
        jittered = np.clip(jittered, 0.05, 0.95)
        inits.append(jittered)

    for idx, init_centers in enumerate(inits):
        if time.perf_counter() - start_time > time_budget * 0.75:
            break
            
        # Optimization formulation:
        # Variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        # Objective: minimize -sum(r_i)
        
        x0 = np.zeros(3 * n)
        x0[:2*n] = init_centers.ravel()
        
        # Initial radii feasible estimation
        diff = init_centers[:, None, :] - init_centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_bound = np.minimum(
            np.minimum(init_centers[:, 0], 1.0 - init_centers[:, 0]),
            np.minimum(init_centers[:, 1], 1.0 - init_centers[:, 1])
        )
        r_init_vals = np.minimum(r_bound, 0.5 * np.min(dist, axis=1)) * 0.9
        r_init_vals = np.maximum(r_init_vals, 0.01)
        x0[2*n:] = r_init_vals
        
        # Bounds
        bounds = []
        for i in range(n):
            # We will enforce bounds on centers dynamically via constraints or bounds
            pass
        
        # Instead of strict bounds everywhere, let's use SLSQP with constraints
        # Constraints:
        # 1. r_i <= x_i <= 1 - r_i  =>  r_i - x_i <= 0, x_i + r_i - 1 <= 0
        # 2. r_i <= y_i <= 1 - r_i
        # 3. dist(c_i, c_j) >= r_i + r_j  =>  dist^2 - (r_i + r_j)^2 >= 0
        # 4. r_i >= 0.001
        
        cons = []
        # Boundary constraints
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]}) # x_i >= r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]}) # x_i <= 1 - r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]}) # y_i >= r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]}) # y_i <= 1 - r_i
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 0.001}) # r_i >= 0.001
            
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: (x[i] - x[j])**2 + (x[n+i] - x[n+j])**2 - (x[2*n+i] + x[2*n+j])**2
                })
                
        def objective(x):
            return -np.sum(x[2*n:])
            
        # Run SLSQP optimization
        res = minimize(objective, x0, method='SLSQP', constraints=cons, 
                       options={'maxiter': 100, 'ftol': 1e-6})
                       
        if res.success or res.fun < 0:
            centers = res.x[:2*n].reshape(n, 2)
            radii = res.x[2*n:]
            
            # Verify validity & strictness (with tolerance margin)
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            
            r_bound = np.minimum(
                np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
                np.minimum(centers[:, 1], 1.0 - centers[:, 1])
            )
            
            # Safe refinement of radii to strictly ensure no overlap
            for _ in range(10):
                r_other = np.minimum(r_bound, np.min(dist - radii[None, :], axis=1) - 1e-8)
                radii = np.maximum(0.001, np.minimum(r_bound, r_other))
                
            # Check valid inside square and no overlaps
            valid = True
            for i in range(n):
                if centers[i, 0] - radii[i] < -1e-9 or centers[i, 0] + radii[i] > 1.0 + 1e-9:
                    valid = False
                if centers[i, 1] - radii[i] < -1e-9 or centers[i, 1] + radii[i] > 1.0 + 1e-9:
                    valid = False
            for i in range(n):
                for j in range(i + 1, n):
                    if dist[i, j] < radii[i] + radii[j] - 1e-9:
                        valid = False
                        
            if valid:
                score = np.sum(radii)
                if score > best_score:
                    best_score = score
                    best_centers = centers.copy()
                    best_radii = radii.copy()

    # Fallback if nothing found
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.99)
        
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
