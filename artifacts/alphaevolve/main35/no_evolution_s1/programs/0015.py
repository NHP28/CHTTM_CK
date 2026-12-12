"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse initial configurations
    initials = []
    
    # 1. Perturbed grid
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.4 / k
    grid_c = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    grid_r = np.full(n, r_init)
    initials.append((grid_c, grid_r))
    
    # 2. Hexagonal-like / perturbed layers
    np.random.seed(42)
    for _ in range(5):
        c = np.random.uniform(0.15, 0.85, size=(n, 2))
        r = np.full(n, 0.08)
        initials.append((c, r))
        
    # 3. Bi-modal sizes (some large, some small)
    for _ in range(5):
        c = np.random.uniform(0.1, 0.9, size=(n, 2))
        r = np.empty(n)
        r[:n//3] = 0.12
        r[n//3:] = 0.05
        initials.append((c, r))

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Constraint indices for distance pairs
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def objective(x):
        # x contains [x0..xn-1, y0..yn-1, r0..rn-1]
        radii = x[2*n:]
        return -np.sum(radii)

    def make_constraints(n):
        cons = []
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})
        
        # Distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i, j in pairs:
            cons.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: (
                    (x[i] - x[j])**2 + (x[n + i] - x[n + j])**2
                )**0.5 - (x[2*n + i] + x[2*n + j])
            })
        return cons

    constraints = make_constraints(n)
    
    # Bounds for variables: centers in [0, 1], radii in [0.01, 0.5]
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n

    for c_init, r_init in initials:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                centers_cand = np.column_stack((res.x[:n], res.x[n:2*n]))
                radii_cand = res.x[2*n:]
                
                # Feasibility check & adjustment with tolerance
                valid = True
                # Check bounds
                for i in range(n):
                    xi, yi, ri = centers_cand[i, 0], centers_cand[i, 1], radii_cand[i]
                    if xi - ri < -1e-9 or xi + ri > 1.0 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1.0 + 1e-9:
                        valid = False
                        break
                if valid:
                    for i, j in pairs:
                        dist = np.linalg.norm(centers_cand[i] - centers_cand[j])
                        if dist < radii_cand[i] + radii_cand[j] - 1e-9:
                            valid = False
                            break
                            
                if valid:
                    score = np.sum(radii_cand)
                    if score > best_score:
                        best_score = score
                        best_centers = centers_cand.copy()
                        best_radii = radii_cand.copy()
        except Exception:
            continue

    # Fallback if no optimization succeeded
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Ensure strict validity by slightly shrinking radii if needed
    for i in range(n):
        best_radii[i] = min(
            best_radii[i],
            best_centers[i, 0],
            1.0 - best_centers[i, 0],
            best_centers[i, 1],
            1.0 - best_centers[i, 1]
        )
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(best_centers[i] - best_centers[j])
            rad_sum = best_radii[i] + best_radii[j]
            if dist < rad_sum:
                # proportionally shrink
                factor = dist / rad_sum * 0.999999
                best_radii[i] *= factor
                best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
