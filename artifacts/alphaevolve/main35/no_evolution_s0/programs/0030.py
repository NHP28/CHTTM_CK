"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout(seed=0):
        rng = np.random.default_rng(seed)
        # Try a few strategies based on n
        if n == 26:
            # Place larger circles near corners and edges, smaller ones in center/fillers
            # Or a perturbed hexagonal / grid with varied radii
            grid_k = int(np.ceil(np.sqrt(n)))
            r_base = 0.4 / grid_k
            centers = []
            radii = []
            for i in range(grid_k):
                for j in range(grid_k):
                    if len(centers) >= n:
                        break
                    x = (i + 0.5) / grid_k + rng.uniform(-0.02, 0.02)
                    y = (j + 0.5) / grid_k + rng.uniform(-0.02, 0.02)
                    x = np.clip(x, 0.1, 0.9)
                    y = np.clip(y, 0.1, 0.9)
                    centers.append([x, y])
                    # vary radii slightly
                    dist_center = np.sqrt((x - 0.5)**2 + (y - 0.5)**2)
                    rad = r_base * (1.0 + 0.5 * dist_center + rng.uniform(-0.2, 0.2))
                    radii.append(max(0.02, rad))
            centers = np.array(centers[:n])
            radii = np.array(radii[:n])
        else:
            k = int(np.ceil(np.sqrt(n)))
            r = 0.4 / k
            centers = np.array([[(i + 0.5) / k + rng.uniform(-0.01, 0.01), 
                                 (j + 0.5) / k + rng.uniform(-0.01, 0.01)] 
                                for i in range(k) for j in range(k)][:n])
            centers = np.clip(centers, r, 1.0 - r)
            radii = np.full(n, r) * rng.uniform(0.8, 1.2, size=n)
            
        # Ensure initial feasibility (shrink radii if needed)
        for _ in range(5):
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        scale = d / (radii[i] + radii[j] + 1e-9)
                        radii[i] *= 0.9 * scale
                        radii[j] *= 0.9 * scale
        return np.hstack([centers.flatten(), radii])

    best_score = -1.0
    best_x = None

    # Constraints for SLSQP
    # 1. Containment: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
    # 2. Non-overlap: ||c_i - c_j|| >= r_i + r_j
    
    def constraint_fun(vars_flat):
        c = vars_flat[:2*n].reshape((n, 2))
        r = vars_flat[2*n:]
        cons = []
        # Containment
        for i in range(n):
            cons.append(c[i, 0] - r[i])
            cons.append(1.0 - c[i, 0] - r[i])
            cons.append(c[i, 1] - r[i])
            cons.append(1.0 - c[i, 1] - r[i])
            cons.append(r[i] - 1e-5)  # radius > 0
        # Non-overlap
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                cons.append(dist - (r[i] + r[j]))
        return np.array(cons)

    def objective(vars_flat):
        r = vars_flat[2*n:]
        return -np.sum(r)

    seed = 0
    while time.perf_counter() - start_time < time_budget * 0.8:
        x0 = generate_initial_layout(seed)
        seed += 1
        
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraint_fun},
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    # Verify validity strictly
                    sol_c = res.x[:2*n].reshape((n, 2))
                    sol_r = res.x[2*n:]
                    valid = True
                    if np.any(sol_r <= 0):
                        valid = False
                    for i in range(n):
                        if sol_c[i, 0] - sol_r[i] < -1e-8 or sol_c[i, 0] + sol_r[i] > 1.0 + 1e-8:
                            valid = False
                        if sol_c[i, 1] - sol_r[i] < -1e-8 or sol_c[i, 1] + sol_r[i] > 1.0 + 1e-8:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(sol_c[i] - sol_c[j]) < sol_r[i] + sol_r[j] - 1e-8:
                                valid = False
                    if valid and score > best_score:
                        best_score = score
                        best_x = res.x.copy()
        except Exception:
            pass

        if time.perf_counter() - start_time > time_budget * 0.8:
            break

    if best_x is None:
        # Fallback to simple grid if optimization didn't yield anything
        best_x = generate_initial_layout(999)

    centers = best_x[:2*n].reshape((n, 2))
    radii = best_x[2*n:]
    
    # Final safe adjustment to guarantee 1e-9 tolerance validity
    radii = np.maximum(radii, 1e-8)
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
    for _ in range(3):
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if d < radii[i] + radii[j]:
                    over = (radii[i] + radii[j] - d) + 1e-9
                    radii[i] -= over / 2
                    radii[j] -= over / 2
        radii = np.maximum(radii, 1e-8)

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
