"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def _generate_initial_layout(n, seed=0):
    rng = np.random.default_rng(seed)
    # Start with some centers and heterogeneous radii
    # e.g., corner circles larger, some medium, some small
    if n == 26:
        # Heuristic layout for n=26
        # 4 corners, some edge circles, some interior
        centers = []
        radii = []
        
        # Corners
        corner_r = 0.15
        corners = [
            [corner_r, corner_r],
            [1 - corner_r, corner_r],
            [corner_r, 1 - corner_r],
            [1 - corner_r, 1 - corner_r]
        ]
        for c in corners:
            centers.append(c)
            radii.append(corner_r)
            
        # Edges
        edge_r = 0.1
        edges = [
            [0.5, edge_r], [edge_r, 0.5], [1 - edge_r, 0.5], [0.5, 1 - edge_r],
            [0.25, edge_r], [0.75, edge_r], [edge_r, 0.25], [edge_r, 0.75],
            [1 - edge_r, 0.25], [1 - edge_r, 0.75], [0.25, 1 - edge_r], [0.75, 1 - edge_r]
        ]
        for c in edges:
            centers.append(c)
            radii.append(edge_r)
            
        # Interior
        int_r = 0.08
        while len(centers) < n:
            # random valid interior point
            x = rng.uniform(0.2, 0.8)
            y = rng.uniform(0.2, 0.8)
            centers.append([x, y])
            radii.append(int_r)
            
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
    else:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        coords = np.linspace(r, 1 - r, k)
        xx, yy = np.meshgrid(coords, coords)
        centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        # add some jitter
        centers += rng.normal(0, 0.01, centers.shape)
        centers = np.clip(centers, r, 1 - r)
        radii = np.full(n, r)
        
    return centers, radii

def _pack_to_vector(centers, radii):
    return np.concatenate([centers.ravel(), radii])

def _vector_to_pack(x, n):
    centers = x[:2*n].reshape((n, 2))
    radii = x[2*n:]
    return centers, radii

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_score = -1.0
    best_centers = None
    best_radii = None
    
    # Try multiple restarts
    seed = 0
    while True:
        elapsed = time.perf_counter() - start_time
        if elapsed > time_budget * 0.75 and best_score > 0:
            break
        if elapsed > time_budget - 0.2:
            break
            
        centers, radii = _generate_initial_layout(n, seed=seed)
        seed += 1
        
        x0 = _pack_to_vector(centers, radii)
        
        # Objective: maximize sum of radii <=> minimize -sum(radii)
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_jac(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad
            
        # Constraints
        constraints = []
        
        # 1. Boundary constraints: r <= x <= 1-r, r <= y <= 1-r
        # i.e., x - r >= 0, 1 - x - r >= 0, y - r >= 0, 1 - y - r >= 0
        def boundary_constr(x):
            c, r = _vector_to_pack(x, n)
            val = []
            for i in range(n):
                val.append(c[i, 0] - r[i])
                val.append(1.0 - c[i, 0] - r[i])
                val.append(c[i, 1] - r[i])
                val.append(1.0 - c[i, 1] - r[i])
                val.append(r[i] - 1e-6) # min radius
            return np.array(val)
            
        constraints.append({'type': 'ineq', 'fun': boundary_constr})
        
        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # i.e., (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        
        def overlap_constr(x):
            c, r = _vector_to_pack(x, n)
            vals = []
            for i, j in pairs:
                dx = c[i, 0] - c[j, 0]
                dy = c[i, 1] - c[j, 1]
                dist_sq = dx*dx + dy*dy
                rad_sum = r[i] + r[j]
                vals.append(dist_sq - rad_sum*rad_sum)
            return np.array(vals)
            
        constraints.append({'type': 'ineq', 'fun': overlap_constr})
        
        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r
            
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            jac=obj_jac,
            constraints=constraints,
            bounds=bounds,
            options={'maxiter': 200, 'ftol': 1e-6}
        )
        
        if res.success or res.status in [0, 3, 4]: # Some convergence or max iter reached with feasible-ish
            c_opt, r_opt = _vector_to_pack(res.x, n)
            # Verify validity strictly
            # Check boundaries and overlaps
            valid = True
            for i in range(n):
                if r_opt[i] <= 0 or c_opt[i, 0] - r_opt[i] < -1e-8 or c_opt[i, 0] + r_opt[i] > 1.0 + 1e-8 \
                   or c_opt[i, 1] - r_opt[i] < -1e-8 or c_opt[i, 1] + r_opt[i] > 1.0 + 1e-8:
                    valid = False
                    break
            if valid:
                for idx, (i, j) in enumerate(pairs):
                    dx = c_opt[i, 0] - c_opt[j, 0]
                    dy = c_opt[i, 1] - c_opt[j, 1]
                    dist = np.sqrt(dx*dx + dy*dy)
                    if dist < r_opt[i] + r_opt[j] - 1e-8:
                        valid = False
                        break
                        
            if valid:
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt.copy()
                    best_radii = r_opt.copy()
                    
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
    if best_centers is not None:
        # Final safe shrink to guarantee absolute validity
        best_radii *= 0.999999
        return best_centers, best_radii
        
    # Fallback
    k = int(np.ceil(np.sqrt(n)))
    r = 0.4 / k
    centers = np.array([[(2 * i + 1) * r / 0.8, (2 * j + 1) * r / 0.8] for i in range(k) for j in range(k)][:n])
    centers = np.clip(centers, r, 1 - r)
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
