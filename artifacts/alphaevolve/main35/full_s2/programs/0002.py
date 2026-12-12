"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout():
        # Mix of different layout heuristics
        layout_type = np.random.randint(0, 3)
        if layout_type == 0:
            # Hexagonal-like / staggered rows
            rows = int(np.ceil(np.sqrt(n)))
            cols = int(np.ceil(n / rows))
            xs = np.linspace(0.1, 0.9, cols)
            ys = np.linspace(0.1, 0.9, rows)
            xx, yy = np.meshgrid(xs, ys)
            centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
            # Add some jitter
            centers += np.random.normal(0, 0.02, centers.shape)
        elif layout_type == 1:
            # Concentric / spiral-ish or random with bias towards boundaries
            centers = np.random.uniform(0.15, 0.85, (n, 2))
        else:
            # Clustered / perturbed grid
            k = int(np.ceil(np.sqrt(n)))
            spacing = 1.0 / (k + 1)
            pts = []
            for i in range(k):
                for j in range(k):
                    pts.append([(i + 1) * spacing, (j + 1) * spacing])
            centers = np.array(pts[:n]) + np.random.uniform(-0.03, 0.03, (n, 2))
            
        centers = np.clip(centers, 0.1, 0.9)
        # Assign varying radii initially
        radii = np.random.uniform(0.04, 0.12, n)
        return centers, radii

    def make_valid(centers, radii):
        # Clip centers to valid initial bounding box for radii
        # Ensure r <= x <= 1-r, r <= y <= 1-r
        for _ in range(5):
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
            # Check pairwise distances and shrink if overlapping
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d > 1e-8:
                            factor = min_d / d
                            # push apart slightly
                            diff = centers[j] - centers[i]
                            centers[i] -= diff * (factor - 1) * 0.5
                            centers[j] += diff * (factor - 1) * 0.5
                        radii[i] *= 0.98
                        radii[j] *= 0.98
        return centers, radii

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Run multiple optimization attempts within time budget
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85 and attempts < 15:
        attempts += 1
        c_init, r_init = generate_initial_layout()
        c_init, r_init = make_valid(c_init, r_init)
        
        # Flatten x0: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])

        # Objective: maximize sum of radii => minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])

        # Constraints
        constraints = []
        
        # 1. Containment constraints: r <= x <= 1-r, r <= y <= 1-r
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]})

        # 2. Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            constraints.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: np.sqrt((x[i] - x[j])**2 + (x[n+i] - x[n+j])**2) - (x[2*n+i] + x[2*n+j])
            })

        # Bounds: radii >= 0.01, coordinates in [0, 1]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.4)] * n

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    x = res.x
                    centers_opt = np.column_stack([x[:n], x[n:2*n]])
                    radii_opt = x[2*n:]
                    # Ensure strict validity
                    centers_opt, radii_opt = make_valid(centers_opt, radii_opt)
                    # Double check validity with 1e-9 tolerance
                    valid = True
                    for i in range(n):
                        r = radii_opt[i]
                        xi, yi = centers_opt[i]
                        if r <= 0 or xi < r - 1e-9 or xi > 1 - r + 1e-9 or yi < r - 1e-9 or yi > 1 - r + 1e-9:
                            valid = False
                            break
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                if np.linalg.norm(centers_opt[i] - centers_opt[j]) < radii_opt[i] + radii_opt[j] - 1e-9:
                                    valid = False
                                    break
                            if not valid:
                                break
                    if valid and score > best_score:
                        best_score = score
                        best_centers = centers_opt
                        best_radii = radii_opt
        except Exception:
                            pass

    if best_centers is not None:
        # Final shrink to guarantee strict validity
        for i in range(n):
            r = best_radii[i]
            best_centers[i, 0] = np.clip(best_centers[i, 0], r, 1.0 - r)
            best_centers[i, 1] = np.clip(best_centers[i, 1], r, 1.0 - r)
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(best_centers[i] - best_centers[j])
                min_r = best_radii[i] + best_radii[j]
                if d < min_r:
                    factor = (d - 1e-8) / min_r
                    best_radii[i] *= max(0.0, factor)
                    best_radii[j] *= max(0.0, factor)
        return best_centers, best_radii

    # Fallback to simple grid if optimization failed
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(i + 0.5) / k, (j + 0.5) / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.9)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
