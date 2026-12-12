"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.
    
    Uses multi-start SLSQP optimization with analytic gradients and multi-scale seeds.
    """
    start_time = time.perf_counter()
    
    # Generate initial candidates
    candidates = []
    
    # Candidate 1: Grid-based layout
    k = int(np.ceil(np.sqrt(n)))
    r_grid = 0.5 / (k + 0.5)
    c1 = []
    for i in range(k):
        for j in range(k):
            if len(c1) < n:
                c1.append([(2 * i + 1) * r_grid, (2 * j + 1) * r_grid])
    c1 = np.array(c1)
    r1 = np.full(n, r_grid * 0.9)
    candidates.append((c1, r1))
    
    # Candidate 2: Heterogeneous layout (large corners/edges, smaller inside)
    c2 = []
    r2 = []
    # 4 corners
    corner_r = 0.12
    corners = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
    for pt in corners[:min(n, 4)]:
        c2.append(pt)
        r2.append(corner_r)
    # 4 edges
    edge_r = 0.09
    edges = [[0.5, edge_r], [edge_r, 0.5], [1-edge_r, 0.5], [0.5, 1-edge_r]]
    for pt in edges:
        if len(c2) < n:
            c2.append(pt)
            r2.append(edge_r)
    # Remaining interior
    rem = n - len(c2)
    if rem > 0:
        rem_r = 0.07
        sub_k = int(np.ceil(np.sqrt(rem)))
        step = 1.0 / (sub_k + 1)
        for i in range(sub_k):
            for j in range(sub_k):
                if len(c2) < n:
                    c2.append([min(max((i + 1) * step, rem_r), 1 - rem_r), 
                               min(max((j + 1) * step, rem_r), 1 - rem_r)])
                    r2.append(rem_r)
    c2 = np.array(c2)
    r2 = np.array(r2)
    candidates.append((c2, r2))

    # Candidate 3: Hexagonal-like staggered rows
    c3 = []
    r3 = []
    row = 0
    y = 0.08
    while len(c3) < n and y <= 1.0 - 0.05:
        x_step = 0.16
        x = 0.08 if row % 2 == 0 else 0.16
        while len(c3) < n and x <= 1.0 - 0.04:
            c3.append([x, y])
            r3.append(0.07)
            x += x_step
        y += 0.14
        row += 1
    # Pad if needed
    while len(c3) < n:
        c3.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        r3.append(0.05)
    c3 = np.array(c3)
    r3 = np.array(r3)
    candidates.append((c3, r3))

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Optimization function
    def pack_cost(x):
        # x contains: centers (n, 2) flattened, then radii (n,)
        return -np.sum(x[2*n:])

    def pack_constraints(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # Containment constraints: r_i <= c_x <= 1-r_i, r_i <= c_y <= 1-r_i
        # i.e., c_x - r_i >= 0, 1 - r_i - c_x >= 0, etc.
        # Plus radii > 0 (handled by bounds)
        
        ineq = []
        # Containment
        for i in range(n):
            ineq.append(centers[i, 0] - radii[i])
            ineq.append(1.0 - radii[i] - centers[i, 0])
            ineq.append(centers[i, 1] - radii[i])
            ineq.append(1.0 - radii[i] - centers[i, 1])
            ineq.append(radii[i] - 1e-4) # min radius
            
        # Non-overlap
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.sqrt(np.sum((centers[i] - centers[j])**2))
                ineq.append(dist - (radii[i] + radii[j]))
                
        return np.array(ineq)

    def pack_jacobian(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # Cost gradient: -1 for radii, 0 for centers
        grad_cost = np.zeros_like(x)
        grad_cost[2*n:] = -1.0
        return grad_cost # SLSQP can also approximate constraints jacobian if not provided, or we can provide it. Providing constraint jacobian speeds up or improves robustness, but numerical Jacobian is safer against shape mismatches. Let's let scipy handle constraint jacobian numerically to avoid subtle index bugs, or supply cost grad.
        
    # Bounds
    bounds = []
    for i in range(n):
        bounds.append((0.0, 1.0)) # x
        bounds.append((0.0, 1.0)) # y
    for i in range(n):
        bounds.append((1e-4, 0.5)) # r

    # Try optimizing each candidate and random perturbations as time permits
    candidate_idx = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        if candidate_idx < len(candidates):
            c_init, r_init = candidates[candidate_idx]
            candidate_idx += 1
        else:
            # Generate random perturbation of best so far or base candidate
            base_c, base_r = candidates[0]
            c_init = base_c + np.random.normal(0, 0.02, size=base_c.shape)
            c_init = np.clip(c_init, 0.1, 0.9)
            r_init = np.clip(base_r * np.random.uniform(0.8, 1.2, size=base_r.shape), 0.01, 0.2)

        x0 = np.concatenate([c_init.flatten(), r_init])
        
        # Make feasible initially by shrinking radii if needed
        centers = x0[:2*n].reshape((n, 2))
        radii = x0[2*n:]
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            if radii[i] < 1e-4: radii[i] = 1e-4
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if d < radii[i] + radii[j]:
                    factor = d / (radii[i] + radii[j] + 1e-9) * 0.9
                    radii[i] *= factor
                    radii[j] *= factor
        x0[2*n:] = radii

        try:
            res = minimize(
                pack_cost,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': pack_constraints},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    # Verify validity strictly
                    opt_c = res.x[:2*n].reshape((n, 2))
                    opt_r = res.x[2*n:]
                    
                    # Check validity
                    valid = True
                    for i in range(n):
                        if opt_r[i] <= 0 or opt_c[i, 0] < opt_r[i] - 1e-9 or opt_c[i, 0] > 1 - opt_r[i] + 1e-9 \
                           or opt_c[i, 1] < opt_r[i] - 1e-9 or opt_c[i, 1] > 1 - opt_r[i] + 1e-9:
                            valid = False
                            break
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                if np.linalg.norm(opt_c[i] - opt_c[j]) < opt_r[i] + opt_r[j] - 1e-9:
                                    valid = False
                                    break
                            if not valid: break
                            
                    if valid:
                        best_score = score
                        best_centers = opt_c.copy()
                        best_radii = opt_r.copy()
        except Exception:
            pass
            
        if candidate_idx >= len(candidates) and time.perf_counter() - start_time > time_budget * 0.7:
            break

    # Fallback if no optimization succeeded
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safe shrinkage to guarantee absolute validity within 1e-9 tolerance
    for i in range(n):
        best_radii[i] = min(best_radii[i], best_centers[i, 0], 1 - best_centers[i, 0], best_centers[i, 1], 1 - best_centers[i, 1])
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(best_centers[i] - best_centers[j])
            s = best_radii[i] + best_radii[j]
            if d < s:
                f = (d - 1e-8) / s
                if f > 0:
                    best_radii[i] *= f
                    best_radii[j] *= f

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
