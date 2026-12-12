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

    def make_initial_guess(n):
        # Generate some good heuristic placements
        centers = []
        radii = []
        
        # Place some in corners (larger)
        corner_r = 0.15
        corners = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(corner_r)
            
        # Place remaining in a grid or randomized
        rem = n - len(centers)
        if rem > 0:
            k = int(np.ceil(np.sqrt(rem)))
            step_x = 1.0 / (k + 1)
            step_y = 1.0 / (np.ceil(rem / k) + 1)
            count = 0
            for i in range(1, k + 1):
                for j in range(1, int(np.ceil(rem / k)) + 1):
                    if count >= rem:
                        break
                    x = i * step_x
                    y = j * step_y
                    centers.append([x, y])
                    radii.append(0.05)
                    count += 1
                    
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        
        # Add slight randomness
        centers += np.random.uniform(-0.01, 0.01, centers.shape)
        # Clip to ensure valid start
        radii = np.clip(radii, 0.01, 0.3)
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)
            
        return np.hstack([centers.flatten(), radii])

    def objective(x):
        # We want to maximize sum of radii, so minimize negative sum
        return -np.sum(x[2*n:])

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Containment constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n):
            r = radii[i]
            cx, cy = centers[i]
            cons.append(cx - r)
            cons.append(1 - r - cx)
            cons.append(cy - r)
            cons.append(1 - r - cy)
            cons.append(r - 0.001)  # r >= 0.001
            
        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
                
        return np.array(cons)

    best_packing = None
    best_score = -1.0

    # Multi-start optimization within time budget
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85 and attempts < 5:
        attempts += 1
        x0 = make_initial_guess(n)
        
        # Bounds: centers in [0, 1], radii in [0.001, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-4}
            )
            
            if res.success or res.fun < 0:
                current_score = -res.fun
                if current_score > best_score:
                    # Verify validity strictly
                    centers_cand = res.x[:2*n].reshape((n, 2))
                    radii_cand = res.x[2*n:]
                    
                    # Shrink radii slightly to guarantee feasibility and strict validity
                    radii_cand *= 0.999
                    
                    valid = True
                    for i in range(n):
                        r = radii_cand[i]
                        cx, cy = centers_cand[i]
                        if r <= 0 or cx - r < -1e-9 or cx + r > 1 + 1e-9 or cy - r < -1e-9 or cy + r > 1 + 1e-9:
                            valid = False
                            break
                    for i in range(n):
                        if not valid:
                            break
                        for j in range(i + 1, n):
                            if np.linalg.norm(centers_cand[i] - centers_cand[j]) < radii_cand[i] + radii_cand[j] - 1e-9:
                                valid = False
                                break
                                
                    if valid and current_score > best_score:
                        best_score = current_score
                        best_packing = (centers_cand.copy(), radii_cand.copy())
        except Exception:
            pass

    if best_packing is not None:
        return best_packing

    # Fallback to simple valid grid packing if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
