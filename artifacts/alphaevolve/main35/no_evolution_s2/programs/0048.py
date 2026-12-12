"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout(n, seed):
        rng = np.random.default_rng(seed)
        # Try a few strategies
        strat = seed % 3
        if strat == 0:
            # Hexagonal-ish / grid with varying sizes
            k = int(np.ceil(np.sqrt(n)))
            centers = []
            radii = []
            for i in range(k):
                for j in range(k):
                    if len(centers) < n:
                        x = (i + 0.5) / k
                        y = (j + 0.5) / k
                        centers.append([x, y])
                        # Corner circles larger, center smaller or vice versa
                        r = 0.4 / k * (1.0 + 0.3 * rng.random())
                        radii.append(r)
            centers = np.array(centers[:n])
            radii = np.array(radii[:n])
        elif strat == 1:
            # Large corners and edges
            centers = []
            radii = []
            # Corners
            corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
            for c in corners[:min(n, 4)]:
                centers.append(c)
                radii.append(0.12)
            # Edges
            edges = [[0.5, 0.1], [0.5, 0.9], [0.1, 0.5], [0.9, 0.5]]
            for c in edges:
                if len(centers) < n:
                    centers.append(c)
                    radii.append(0.1)
            # Fill the rest randomly
            while len(centers) < n:
                centers.append([rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)])
                radii.append(0.06)
            centers = np.array(centers)
            radii = np.array(radii)
        else:
            # Pure random with bias towards boundary
            centers = rng.uniform(0.15, 0.85, size=(n, 2))
            radii = rng.uniform(0.05, 0.12, size=n)

        # Ensure inside box initially
        for i in range(n):
            radii[i] = np.clip(radii[i], 0.03, 0.25)
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        
        return centers, radii

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vector_to_pack(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    def objective(x):
        # We want to maximize sum of radii, so minimize negative sum
        radii = x[2*n:]
        return -np.sum(radii)

    def constraints_func(x):
        centers, radii = vector_to_pack(x)
        cons = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 0])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 1])
            cons.append(radii[i] - 0.01)  # minimum radius

        # Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
                
        return np.array(cons)

    best_centers = None
    best_radii = None
    best_score = -1.0

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        seed += 1
        centers_init, radii_init = generate_initial_layout(n, seed)
        x0 = pack_to_vector(centers_init, radii_init)
        
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.01, 0.4)) # r

        # Quick check of constraints at x0, slightly shrink radii if needed to make feasible
        cons_val = constraints_func(x0)
        if np.any(cons_val < -1e-5):
            # Scale down radii slightly
            radii_init *= 0.8
            x0 = pack_to_vector(centers_init, radii_init)

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                centers, radii = vector_to_pack(res.x)
                # Verify strict validity and fix tiny floating point inaccuracies
                valid = True
                score = np.sum(radii)
                
                # Enforce exact feasibility by shrinking radii slightly if needed
                for i in range(n):
                    radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                
                for i in range(n):
                    if radii[i] <= 0 or centers[i, 0] < radii[i] - 1e-9 or centers[i, 0] > 1.0 - radii[i] + 1e-9:
                        valid = False
                    if centers[i, 1] < radii[i] - 1e-9 or centers[i, 1] > 1.0 - radii[i] + 1e-9:
                        valid = False

                for i in range(n):
                    for j in range(i + 1, n):
                        d = np.linalg.norm(centers[i] - centers[j])
                        if d < radii[i] + radii[j] - 1e-9:
                            # Push apart or shrink
                            excess = (radii[i] + radii[j]) - d
                            if excess > 0:
                                radii[i] -= excess / 2.0
                                radii[j] -= excess / 2.0

                score = np.sum(radii)
                if valid and score > best_score:
                    best_score = score
                    best_centers = centers.copy()
                    best_radii = radii.copy()
        except Exception:
            pass

        if time.perf_counter() - start_time > time_budget * 0.85:
            break

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final guarantee of strict validity
    for i in range(n):
        best_radii[i] = min(best_radii[i], best_centers[i, 0], 1.0 - best_centers[i, 0], best_centers[i, 1], 1.0 - best_centers[i, 1])
        best_radii[i] = max(best_radii[i], 1e-5)
    
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(best_centers[i] - best_centers[j])
            min_d = best_radii[i] + best_radii[j]
            if d < min_d:
                factor = (d / min_d) * 0.999999999
                best_radii[i] *= factor
                best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
