"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layout():
        # Mix of different heuristic structures
        # Strategy 1: Hexagonal-like / perturbed grid with varying radii
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        # Add some jitter
        centers += np.random.uniform(-0.03, 0.03, centers.shape)
        
        # Varying initial radii
        radii = np.random.uniform(0.04, 0.08, n)
        
        # Clip centers to allow space for radii
        return centers, radii

    def make_valid(centers, radii):
        # Feasibility repair: shrink radii and shift centers slightly if needed
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(50):
            changed = False
            for i in range(n):
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                if radii[i] < 1e-5:
                    radii[i] = 1e-5
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        if d > 1e-8:
                            overlap = s - d
                            dir_vec = (centers[j] - centers[i]) / d
                            # Move apart
                            centers[i] -= dir_vec * (overlap * 0.5)
                            centers[j] += dir_vec * (overlap * 0.5)
                        radii[i] *= 0.95
                        radii[j] *= 0.95
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        return centers, radii

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Optimization objective: maximize sum of radii -> minimize negative sum
    def objective(x):
        return -np.sum(x[2*n:])

    def objective_grad(x):
        grad = np.zeros_n = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    # Constraints
    # 1. Non-overlap: dist(c_i, c_j) >= r_i + r_j  =>  dist^2 >= (r_i + r_j)^2
    # 2. Containment: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
    
    num_pairs = n * (n - 1) // 2
    pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def constraint_overlap(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        res = np.zeros(num_pairs)
        for idx, (i, j) in enumerate(pair_indices):
            d2 = np.sum((centers[i] - centers[j])**2)
            res[idx] = d2 - (radii[i] + radii[j])**2
        return res

    def constraint_bounds_box(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        res = np.zeros(4 * n)
        for i in range(n):
            res[4*i + 0] = centers[i, 0] - radii[i]
            res[4*i + 1] = 1.0 - radii[i] - centers[i, 0]
            res[4*i + 2] = centers[i, 1] - radii[i]
            res[4*i + 3] = 1.0 - radii[i] - centers[i, 1]
        return res

    constraints = [
        {'type': 'ineq', 'fun': constraint_overlap},
        {'type': 'ineq', 'fun': constraint_bounds_box}
    ]

    # Bounds for variables: centers in [0, 1], radii in [0.01, 0.5]
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n

    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        attempts += 1
        centers, radii = get_initial_layout()
        centers, radii = make_valid(centers, radii)
        
        x0 = np.concatenate([centers.ravel(), radii])
        
        # Run SLSQP optimization
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                cur_centers = res.x[:2*n].reshape((n, 2))
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = make_valid(cur_centers, cur_radii)
                score = np.sum(cur_radii)
                if score > best_score:
                    best_score = score
                    best_centers = cur_centers.copy()
                    best_radii = cur_radii.copy()
        except Exception:
            pass
        
        if attempts >= 10:
            break

    if best_centers is None:
        # Fallback to simple valid grid if optimization failed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        best_centers = np.array([[(i + 0.5) * 2 * r, (j + 0.5) * 2 * r] for i in range(k) for j in range(k)][:n])
        best_centers = np.clip(best_centers, r, 1.0 - r)
        best_radii = np.full(n, r * 0.9)

    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
