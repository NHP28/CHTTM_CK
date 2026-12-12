"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layout(seed):
        rng = np.random.default_rng(seed)
        # Try a few structural concepts:
        # 1. Hexagonal-ish layout with variable sizes (larger corners/edges, smaller center)
        # 2. Random layout with varied sizes
        choice = rng.integers(0, 3)
        if choice == 0:
            # Grid with perturbed positions and varied radii
            k = int(np.ceil(np.sqrt(n)))
            coords = []
            radii_list = []
            for i in range(k):
                for j in range(k):
                    if len(coords) < n:
                        x = (i + 0.5 + rng.uniform(-0.15, 0.15)) / k
                        y = (j + 0.5 + rng.uniform(-0.15, 0.15)) / k
                        x = np.clip(x, 0.1, 0.9)
                        y = np.clip(y, 0.1, 0.9)
                        coords.append([x, y])
                        # Larger near boundaries
                        dist_edge = min(x, 1-x, y, 1-y)
                        r = 0.05 + 0.08 * (0.5 - abs(dist_edge - 0.2))
                        radii_list.append(max(0.02, r))
            coords = np.array(coords[:n])
            radii_list = np.array(radii_list[:n])
        elif choice == 1:
            # Concentric / ring + center
            coords = []
            radii_list = []
            # Place some in corners
            corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85],
                       [0.5, 0.15], [0.5, 0.85], [0.15, 0.5], [0.85, 0.5]]
            for c in corners[:min(n, len(corners))]:
                coords.append([c[0] + rng.uniform(-0.05, 0.05), c[1] + rng.uniform(-0.05, 0.05)])
                radii_list.append(0.12)
            while len(coords) < n:
                coords.append([rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)])
                radii_list.append(0.05)
            coords = np.array(coords)
            radii_list = np.array(radii_list)
        else:
            # Pure random valid-ish start
            coords = rng.uniform(0.15, 0.85, size=(n, 2))
            radii_list = rng.uniform(0.04, 0.10, size=n)

        x0 = np.hstack([coords.flatten(), radii_list])
        return x0

    def objective(x):
        return -np.sum(x[2*n:])

    def constraints_func(x):
        coords = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Box constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n):
            cons.append(coords[i, 0] - radii[i])
            cons.append(1 - radii[i] - coords[i, 0])
            cons.append(coords[i, 1] - radii[i])
            cons.append(1 - radii[i] - coords[i, 1])
            cons.append(radii[i] - 0.01) # min radius

        # Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dx = coords[i, 0] - coords[j, 0]
                dy = coords[i, 1] - coords[j, 1]
                dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                cons.append(dist - (radii[i] + radii[j]))

        return np.array(cons)

    best_score = -1.0
    best_centers = None
    best_radii = None

    # Fallback initial valid packing (grid)
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.45 / k
    fallback_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    fallback_radii = np.full(n, r_init)
    
    best_centers = fallback_centers
    best_radii = fallback_radii
    best_score = np.sum(best_radii)

    seed = 0
    while time.perf_counter() - start_time < time_budget - 0.3:
        try:
            x0 = get_initial_layout(seed)
            seed += 1

            # Bounds
            bounds = []
            for i in range(n):
                bounds.append((0.0, 1.0)) # x
                bounds.append((0.0, 1.0)) # y
            for i in range(n):
                bounds.append((0.01, 0.4)) # r

            # Quick check if initial constraints are heavily violated, adjust radii down if needed
            coords = x0[:2*n].reshape((n, 2))
            radii = x0[2*n:]
            for i in range(n):
                radii[i] = min(radii[i], coords[i,0], 1-coords[i,0], coords[i,1], 1-coords[i,1])
            x0[2*n:] = np.maximum(radii, 0.01)

            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )

            if res.success or res.fun < -best_score:
                coords = res.x[:2*n].reshape((n, 2))
                radii = res.x[2*n:]
                
                # Ensure strict feasibility by slightly shrinking radii and validating
                min_r_shrink = 1e-5
                # Check box and overlap
                feasible = True
                for i in range(n):
                    if radii[i] <= 0: feasible = False
                    if coords[i, 0] - radii[i] < -1e-9 or coords[i, 0] + radii[i] > 1 + 1e-9: feasible = False
                    if coords[i, 1] - radii[i] < -1e-9 or coords[i, 1] + radii[i] > 1 + 1e-9: feasible = False
                for i in range(n):
                    for j in range(i + 1, n):
                        d = np.linalg.norm(coords[i] - coords[j])
                        if d < radii[i] + radii[j] - 1e-9:
                            feasible = False

                if feasible:
                    current_score = np.sum(radii)
                    if current_score > best_score:
                        best_score = current_score
                        best_centers = coords
                        best_radii = radii
        except Exception:
            pass

    # Final post-process: enforce strict validity with tolerance 1e-9
    # Shrink radii slightly if needed to guarantee absolute validity
    for _ in range(5):
        valid = True
        for i in range(n):
            best_radii[i] = min(best_radii[i], best_centers[i, 0], 1 - best_centers[i, 0], best_centers[i, 1], 1 - best_centers[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(best_centers[i] - best_centers[j])
                if d < best_radii[i] + best_radii[j]:
                    valid = False
                    excess = (best_radii[i] + best_radii[j] - d) / 2.0 + 1e-9
                    best_radii[i] = max(0.001, best_radii[i] - excess)
                    best_radii[j] = max(0.001, best_radii[j] - excess)
        if valid:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
