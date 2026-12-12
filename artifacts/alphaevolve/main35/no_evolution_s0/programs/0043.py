"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate an initial diverse layout
    # Mix of large corner/edge circles and smaller interior circles
    np.random.seed(42)
    
    def generate_initial_layout():
        centers = []
        radii = []
        
        # Place some larger circles near corners and edges
        # 4 corners
        corner_r = 0.15
        corners = [
            [corner_r, corner_r],
            [1.0 - corner_r, corner_r],
            [corner_r, 1.0 - corner_r],
            [1.0 - corner_r, 1.0 - corner_r]
        ]
        for c in corners[:min(4, n)]:
            centers.append(c)
            radii.append(corner_r)
            
        # Fill remaining with grid of smaller/medium circles
        rem = n - len(centers)
        k = int(np.ceil(np.sqrt(rem))) if rem > 0 else 0
        if k > 0:
            xs = np.linspace(0.2, 0.8, k)
            ys = np.linspace(0.2, 0.8, k)
            for x in xs:
                for y in ys:
                    if len(centers) < n:
                        centers.append([x, y])
                        radii.append(0.08)
                        
        # Fallback if needed
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.05)
            
        centers = np.array(centers[:n], dtype=float)
        radii = np.array(radii[:n], dtype=float)
        return centers, radii

    best_centers, best_radii = generate_initial_layout()
    best_score = 0.0

    def pack_to_vector(c, r):
        return np.concatenate([c.flatten(), r])

    def vector_to_pack(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    def objective(x):
        # We want to maximize sum of radii, so minimize negative sum
        _, radii = vector_to_pack(x)
        return -np.sum(radii)

    def jacobian(x):
        # derivative of objective wrt centers is 0, wrt radii is -1
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    # Constraints
    # 1. Square bounds: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
    # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
    
    def constraint_bounds(x):
        centers, radii = vector_to_pack(x)
        # x >= r => x - r >= 0
        # 1 - x >= r => 1 - x - r >= 0
        res = []
        for i in range(n):
            res.append(centers[i, 0] - radii[i])
            res.append(1.0 - centers[i, 0] - radii[i])
            res.append(centers[i, 1] - radii[i])
            res.append(1.0 - centers[i, 1] - radii[i])
            res.append(radii[i] - 1e-4) # min radius
        return np.array(res)

    def constraint_overlap(x):
        centers, radii = vector_to_pack(x)
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                res.append(dist - (radii[i] + radii[j]))
        return np.array(res)

    def make_valid(centers, radii):
        # Ensure strict validity by shrinking radii slightly if needed
        for _ in range(5):
            valid = True
            for i in range(n):
                radii[i] = max(1e-4, radii[i])
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        valid = False
                        factor = d / min_d * 0.999
                        radii[i] *= factor
                        radii[j] *= factor
            if valid:
                break
        return centers, radii

    # Run optimizer with multiple restarts while time permits
    attempts = 0
    while time.perf_counter() - start_time < time_budget * 0.8:
        if attempts > 0:
            c, r = generate_initial_layout()
            # perturb
            c += np.random.normal(0, 0.05, c.shape)
            r += np.random.normal(0, 0.01, r.shape)
            c, r = make_valid(c, r)
        else:
            c, r = generate_initial_layout()
            c, r = make_valid(c, r)

        x0 = pack_to_vector(c, r)
        
        cons = [
            {'type': 'ineq', 'fun': constraint_bounds},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = minimize(objective, x0, method='SLSQP', jac=jacobian, constraints=cons,
                           options={'maxiter': 200, 'ftol': 1e-6})
            if res.success or res.status:
                fc, fr = vector_to_pack(res.x)
                fc, fr = make_valid(fc, fr)
                score = np.sum(fr)
                if score > best_score:
                    best_score = score
                    best_centers, best_radii = fc, fr
        except Exception:
            pass

        attempts += 1
        if attempts >= 5: # Limit restarts to avoid timeout
            break

    # Final validity check and adjustment
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
