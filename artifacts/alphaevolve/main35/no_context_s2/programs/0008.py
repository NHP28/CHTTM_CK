"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    time_limit = start_time + time_budget * 0.85

    # Initial arrangement using a slightly perturbed grid
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / (k + 1)
    
    xs = np.linspace(r_init, 1 - r_init, k)
    ys = np.linspace(r_init, 1 - r_init, k)
    xx, yy = np.meshgrid(xs, ys)
    centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    
    rng = np.random.default_rng(123)
    centers += rng.uniform(-0.015, 0.015, size=centers.shape)
    centers = np.clip(centers, 0.05, 0.95)
    
    radii = np.full(n, 0.05)
    
    # Physics-based relaxation loop to find a good packing configuration
    for iteration in range(300):
        if time.perf_counter() > time_limit:
            break
            
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-12
        min_dist = radii[:, None] + radii[None, :]
        overlap = min_dist - dist
        
        np.fill_diagonal(overlap, 0)
        overlap = np.maximum(0, overlap)
        
        dir_vec = diff / dist[..., None]
        pair_force = np.sum(dir_vec * overlap[..., None], axis=1)
        
        centers += 0.08 * pair_force
        
        # Keep centers safely inside boundaries
        centers[:, 0] = np.clip(centers[:, 0], 0.05, 0.95)
        centers[:, 1] = np.clip(centers[:, 1], 0.05, 0.95)

    # Maximize sum of radii using SLSQP
    bounds = [(1e-6, 0.5)] * n
    
    cons = []
    for i in range(n):
        cons.append({'type': 'ineq', 'fun': lambda r, i=i: centers[i, 0] - r[i]})
        cons.append({'type': 'ineq', 'fun': lambda r, i=i: 1 - centers[i, 0] - r[i]})
        cons.append({'type': 'ineq', 'fun': lambda r, i=i: centers[i, 1] - r[i]})
        cons.append({'type': 'ineq', 'fun': lambda r, i=i: 1 - centers[i, 1] - r[i]})
        
    for i in range(n):
        for j in range(i + 1, n):
            d_ij = np.linalg.norm(centers[i] - centers[j])
            cons.append({'type': 'ineq', 'fun': lambda r, i=i, j=j, d=d_ij: d - r[i] - r[j]})
            
    res = scipy.optimize.minimize(
        lambda r: -np.sum(r), 
        radii, 
        method='SLSQP', 
        bounds=bounds, 
        constraints=cons, 
        options={'maxiter': 250, 'ftol': 1e-7}
    )
    
    if res.success:
        radii = np.maximum(1e-6, res.x)
    
    # Strict correction pass to guarantee validity under strict floating-point tolerances
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
        
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            if radii[i] + radii[j] > d:
                excess = (radii[i] + radii[j] - d) / 2.0 + 1e-8
                radii[i] = max(1e-6, radii[i] - excess)
                radii[j] = max(1e-6, radii[j] - excess)

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
