"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()
    
    def get_candidates(n):
        cands = []
        
        # 1. Grid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers1 = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii1 = np.full(n, r * 0.95)
        cands.append((centers1, radii1))
        
        # 2. Heterogeneous layout: Larger in corners, smaller in center
        centers2 = np.random.uniform(0.15, 0.85, size=(n, 2))
        # Place some in corners
        if n >= 4:
            centers2[0] = [0.15, 0.15]
            centers2[1] = [0.85, 0.15]
            centers2[2] = [0.15, 0.85]
            centers2[3] = [0.85, 0.85]
        radii2 = np.linspace(0.08, 0.03, n)
        np.random.shuffle(radii2)
        cands.append((centers2, radii2))
        
        # 3. Concentric/ring layers
        centers3 = []
        radii3 = []
        # Corners
        corners = [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.5, 0.2], [0.2, 0.5], [0.8, 0.5], [0.5, 0.8]]
        for i in range(min(n, len(corners))):
            centers3.append(corners[i])
            radii3.append(0.15)
        while len(centers3) < n:
            centers3.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii3.append(0.05)
        cands.append((np.array(centers3), np.array(radii3)))
        
        return cands

    def pack_cost(x):
        # x contains [c_0_x, c_0_y, r_0, c_1_x, c_1_y, r_1, ...]
        arr = x.reshape((n, 3))
        # We want to maximize sum of radii, so minimize -sum(radii)
        return -np.sum(arr[:, 2])

    def make_constraints():
        cons = []
        # Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # r_i > 0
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

        # Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, idx1=i, idx2=j: (
                        np.sqrt((x[3*idx1] - x[3*idx2])**2 + (x[3*idx1+1] - x[3*idx2+1])**2)
                        - (x[3*idx1+2] + x[3*idx2+2])
                    )
                })
        return cons

    constraints = make_constraints()
    
    best_packing = None
    best_score = -1.0

    candidates = get_candidates(n)
    
    # Add some perturbed random ones if time permits
    while time.perf_counter() - start_time < time_budget * 0.7:
        cands = get_candidates(n)
        for centers, radii in cands:
            if time.perf_counter() - start_time >= time_budget * 0.85:
                break
            
            # Flatten to optimization vector
            x0 = np.empty(3 * n)
            x0[0::3] = centers[:, 0]
            x0[1::3] = centers[:, 1]
            x0[2::3] = radii
            
            # Bounds for variables
            bounds = []
            for _ in range(n):
                bounds.extend([(0.0, 1.0), (0.0, 1.0), (1e-4, 0.5)])
                
            try:
                res = minimize(
                    pack_cost,
                    x0,
                    method='SLSQP',
                    constraints=constraints,
                    bounds=bounds,
                    options={'maxiter': 100, 'ftol': 1e-6}
                )
                
                if res.success or res.fun < 0:
                    x_opt = res.x
                    centers_opt = np.column_stack((x_opt[0::3], x_opt[1::3]))
                    radii_opt = x_opt[2::3]
                    
                    # Validate and fix minor constraint violations via slight shrinkage
                    valid = True
                    # Check bounds and overlaps with tolerance
                    for i in range(n):
                        r_i = radii_opt[i]
                        x_i, y_i = centers_opt[i]
                        if r_i <= 0 or x_i < r_i - 1e-9 or x_i > 1 - r_i + 1e-9 or y_i < r_i - 1e-9 or y_i > 1 - r_i + 1e-9:
                            valid = False
                    
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                dist = np.linalg.norm(centers_opt[i] - centers_opt[j])
                                if dist < radii_opt[i] + radii_opt[j] - 1e-9:
                                    # Shrink slightly
                                    excess = (radii_opt[i] + radii_opt[j]) - dist
                                    radii_opt[i] -= excess / 2.0
                                    radii_opt[j] -= excess / 2.0
                        
                        score = np.sum(radii_opt)
                        if score > best_score:
                            best_score = score
                            best_packing = (centers_opt.copy(), radii_opt.copy())
            except Exception:
                pass
        
        # Break early if we already have a solid solution and time is running out
        if best_score > 2.2 and time.perf_counter() - start_time > time_budget * 0.5:
            break

    if best_packing is not None:
        centers, radii = best_packing
    else:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.99
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)

    # Final safety check & adjustment to guarantee absolute validity
    for i in range(n):
        radii[i] = max(radii[i], 1e-5)
        centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
        centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])

    for _ in range(3):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                min_d = radii[i] + radii[j]
                if dist < min_d:
                    diff = min_d - dist + 1e-8
                    radii[i] -= diff / 2.0
                    radii[j] -= diff / 2.0
                    changed = True
        if not changed:
            break

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
