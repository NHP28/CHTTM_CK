"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_guess(n):
        centers = []
        radii = []
        # Strategy: Place some larger circles at corners and edges, and fill the interior
        # For n = 26:
        # 4 corners
        corner_r = 0.12
        corners = [
            [corner_r, corner_r],
            [1 - corner_r, corner_r],
            [corner_r, 1 - corner_r],
            [1 - corner_r, 1 - corner_r]
        ]
        for c in corners:
            centers.append(c)
            radii.append(corner_r)
        
        # Some edge circles
        edge_r = 0.09
        edges = [
            [0.5, edge_r],
            [edge_r, 0.5],
            [1 - edge_r, 0.5],
            [0.5, 1 - edge_r],
            [0.25, edge_r],
            [0.75, edge_r],
            [0.25, 1 - edge_r],
            [0.75, 1 - edge_r],
            [edge_r, 0.25],
            [edge_r, 0.75],
            [1 - edge_r, 0.25],
            [1 - edge_r, 0.75]
        ]
        for c in edges:
            if len(centers) < n:
                centers.append(c)
                radii.append(edge_r)
                
        # Fill remaining with smaller inner circles
        inner_r = 0.07
        while len(centers) < n:
            # try random or grid positions in the center
            cx = np.random.uniform(0.2, 0.8)
            cy = np.random.uniform(0.2, 0.8)
            centers.append([cx, cy])
            radii.append(inner_r)
            
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        
        # Pack into 3n vector: [x0, y0, r0, x1, y1, r1, ...]
        x = np.empty(3 * n)
        for i in range(n):
            x[3*i] = centers[i, 0]
            x[3*i+1] = centers[i, 1]
            x[3*i+2] = radii[i]
        return x

    def unpack(x):
        n = len(x) // 3
        centers = np.zeros((n, 2))
        radii = np.zeros(n)
        for i in range(n):
            centers[i, 0] = x[3*i]
            centers[i, 1] = x[3*i+1]
            radii[i] = x[3*i+2]
        return centers, radii

    def objective(x):
        # We want to maximize sum of radii -> minimize negative sum of radii
        radii = x[2::3]
        return -np.sum(radii)

    def objective_jac(x):
        n = len(x) // 3
        jac = np.zeros_like(x)
        jac[2::3] = -1.0
        return jac

    def constraints_func(x):
        centers, radii = unpack(x)
        n = len(radii)
        
        # Containment constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0, etc.
        containment = []
        for i in range(n):
            containment.append(centers[i, 0] - radii[i])
            containment.append(1.0 - radii[i] - centers[i, 0])
            containment.append(centers[i, 1] - radii[i])
            containment.append(1.0 - radii[i] - centers[i, 1])
            containment.append(radii[i] - 1e-5) # radius > 0
            
        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j -> dist^2 >= (r_i + r_j)^2
        overlaps = []
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist_sq = dx*dx + dy*dy
                min_dist = radii[i] + radii[j]
                overlaps.append(dist_sq - min_dist*min_dist)
                
        return np.concatenate([containment, overlaps])

    best_score = -1.0
    best_centers = None
    best_radii = None

    # Run multi-start optimization
    while time.perf_counter() - start_time < time_budget - 0.3:
        x0 = generate_initial_guess(n)
        
        # Bounds to keep variables somewhat reasonable
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
            bounds.append((0.001, 0.5)) # r

        # Quick feasibility repair on initial guess
        centers, radii = unpack(x0)
        for i in range(n):
            radii[i] = np.clip(radii[i], 0.005, 0.3)
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        for i in range(n):
            x0[3*i] = centers[i, 0]
            x0[3*i+1] = centers[i, 1]
            x0[3*i+2] = radii[i]

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_jac,
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 300, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                centers, radii = unpack(res.x)
                # Verify validity strictly and find exact safe scaling
                valid = True
                # Check containment
                for i in range(n):
                    if not (radii[i] <= centers[i, 0] <= 1 - radii[i] and radii[i] <= centers[i, 1] <= 1 - radii[i]):
                        valid = False
                # Check overlaps
                for i in range(n):
                    for j in range(i + 1, n):
                        dist = np.linalg.norm(centers[i] - centers[j])
                        if dist < radii[i] + radii[j] - 1e-10:
                            valid = False
                
                if valid:
                    score = np.sum(radii)
                    if score > best_score:
                        best_score = score
                        best_centers = centers.copy()
                        best_radii = radii.copy()
        except Exception:
            pass
            
        if best_score > 0 and time.perf_counter() - start_time > time_budget * 0.7:
            break

    if best_centers is None:
        # Fallback to simple grid if optimization didn't yield anything
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        
    # Final safety shrink to guarantee 1e-9 tolerance validity
    for _ in range(3):
        for i in range(n):
            best_radii[i] = min(best_radii[i], best_centers[i, 0], 1 - best_centers[i, 0], best_centers[i, 1], 1 - best_centers[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(best_centers[i] - best_centers[j])
                s = best_radii[i] + best_radii[j]
                if dist < s:
                    factor = dist / s * 0.999999999
                    best_radii[i] *= factor
                    best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
