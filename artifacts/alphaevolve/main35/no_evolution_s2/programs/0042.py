"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Define bounds for [x, y, r] for each circle
    # x in [r, 1-r], y in [r, 1-r], r in [0.01, 0.5]
    
    def get_constraints(n):
        cons = []
        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                def non_overlap(vars, i=i, j=j):
                    xi, yi, ri = vars[3*i], vars[3*i+1], vars[3*i+2]
                    xj, yj, rj = vars[3*j], vars[3*j+1], vars[3*j+2]
                    dx = xi - xj
                    dy = yi - yj
                    return np.sqrt(dx*dx + dy*dy) - (ri + rj)
                cons.append({'type': 'ineq', 'fun': non_overlap})
                
        # Containment constraints
        for i in range(n):
            def box_xmin(vars, i=i):
                return vars[3*i] - vars[3*i+2]
            def box_xmax(vars, i=i):
                return 1.0 - vars[3*i] - vars[3*i+2]
            def box_ymin(vars, i=i):
                return vars[3*i+1] - vars[3*i+2]
            def box_ymax(vars, i=i):
                return 1.0 - vars[3*i+1] - vars[3*i+2]
            cons.append({'type': 'ineq', 'fun': box_xmin})
            cons.append({'type': 'ineq', 'fun': box_xmax})
            cons.append({'type': 'ineq', 'fun': box_ymin})
            cons.append({'type': 'ineq', 'fun': box_ymax})
        return cons

    constraints = get_constraints(n)
    
    # Generate initial candidates
    candidates = []
    
    # Candidate 1: Grid-based with varied sizes
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    x_coords = np.linspace(r_base, 1 - r_base, k)
    y_coords = np.linspace(r_base, 1 - r_base, k)
    grid_centers = []
    for x in x_coords:
        for y in y_coords:
            grid_centers.append([x, y])
    grid_centers = np.array(grid_centers[:n])
    
    # Make some circles larger (e.g. corners)
    radii_1 = np.full(n, r_base)
    for i in range(n):
        # Corner bias
        dist_corner = min(grid_centers[i,0], 1-grid_centers[i,0]) + min(grid_centers[i,1], 1-grid_centers[i,1])
        radii_1[i] = max(0.02, r_base * (1.2 - 0.5 * dist_corner))
    
    x0_1 = np.zeros(3 * n)
    for i in range(n):
        x0_1[3*i] = grid_centers[i, 0]
        x0_1[3*i+1] = grid_centers[i, 1]
        x0_1[3*i+2] = radii_1[i]
    candidates.append(x0_1)
    
    # Candidate 2: Random jittered grid
    np.random.seed(42)
    for _ in range(3):
        centers_rand = grid_centers + np.random.uniform(-0.02, 0.02, grid_centers.shape)
        centers_rand = np.clip(centers_rand, 0.1, 0.9)
        radii_rand = np.random.uniform(0.03, 0.08, n)
        x0_rand = np.zeros(3 * n)
        for i in range(n):
            x0_rand[3*i] = centers_rand[i, 0]
            x0_rand[3*i+1] = centers_rand[i, 1]
            x0_rand[3*i+2] = radii_rand[i]
        candidates.append(x0_rand)

    best_score = -1.0
    best_x = None
    
    bounds = []
    for _ in range(n):
        bounds.extend([(0.01, 0.99), (0.01, 0.99), (0.001, 0.49)])
        
    def objective(vars):
        # We want to maximize sum of radii, so minimize negative sum
        return -np.sum(vars[2::3])

    # Run optimization for each candidate until time budget allows
    for idx, x0 in enumerate(candidates):
        if time.perf_counter() - start_time > time_budget * 0.75:
            break
            
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-4}
            )
            
            # Check validity and score
            current_vars = res.x
            score = -res.fun
            
            # Verify constraints strictly
            valid = True
            radii = current_vars[2::3]
            centers = np.column_stack((current_vars[0::3], current_vars[1::3]))
            
            if np.any(radii <= 0):
                valid = False
            for i in range(n):
                if centers[i, 0] - radii[i] < -1e-7 or centers[i, 0] + radii[i] > 1.0 + 1e-7:
                    valid = False
                if centers[i, 1] - radii[i] < -1e-7 or centers[i, 1] + radii[i] > 1.0 + 1e-7:
                    valid = False
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    if dist < radii[i] + radii[j] - 1e-7:
                        valid = False
                        
            if valid and score > best_score:
                best_score = score
                best_x = current_vars
        except Exception:
            continue
            
    if best_x is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        return centers, radii
        
    # Extract final centers and radii, and shrink slightly to guarantee strict validity
    centers = np.column_stack((best_x[0::3], best_x[1::3]))
    radii = best_x[2::3] * 0.995
    
    # Final clipping to ensure absolute containment
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
        
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
