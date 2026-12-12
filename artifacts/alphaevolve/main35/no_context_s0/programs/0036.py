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
    
    # Initial grid-based layout for fallback and starting point
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / k
    best_centers = np.array([[(2 * i + 1) * r_base, (2 * j + 1) * r_base] for i in range(k) for j in range(k)][:n])
    best_radii = np.full(n, r_base * 0.95)
    best_score = np.sum(best_radii)

    def pack_score(x):
        return -np.sum(x[2*n:])

    # We pack variables as [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
    bounds = [(0, 1)] * (2 * n) + [(1e-5, 0.5)] * n

    # Vectorized constraints for faster evaluation and better convergence
    def constraint_containment(x):
        X = x[:n]
        Y = x[n:2*n]
        R = x[2*n:]
        c1 = X - R
        c2 = (1.0 - X) - R
        c3 = Y - R
        c4 = (1.0 - Y) - R
        return np.concatenate([c1, c2, c3, c4])

    # Pre-compute pairs for distance constraint
    tri_i, tri_j = np.triu_indices(n, k=1)

    def constraint_overlap(x):
        X = x[:n]
        Y = x[n:2*n]
        R = x[2*n:]
        dx = X[tri_i] - X[tri_j]
        dy = Y[tri_i] - Y[tri_j]
        dist = np.sqrt(dx**2 + dy**2 + 1e-16)
        return dist - (R[tri_i] + R[tri_j])

    cons = [
        {'type': 'ineq', 'fun': constraint_containment},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]

    # Try several randomized perturbations with vectorized constraints and SLSQP
    num_tries = 14
    for attempt in range(num_tries):
        if time.perf_counter() - start_time > 0.82 * time_budget:
            break

        rng = np.random.default_rng(2026 + attempt)
        if attempt == 0:
            init_X = best_centers[:, 0]
            init_Y = best_centers[:, 1]
            init_R = best_radii * 0.95
        elif attempt == 1:
            # Hexagonal-like perturbation
            init_X = best_centers[:, 0] + np.where(np.arange(n) % 2 == 0, 0.035, -0.035)
            init_Y = best_centers[:, 1] + np.where(np.arange(n) % 3 == 0, 0.025, -0.025)
            init_X = np.clip(init_X, 0.05, 0.95)
            init_Y = np.clip(init_Y, 0.05, 0.95)
            init_R = np.full(n, r_base * 0.9)
        elif attempt == 2:
            # Spiral layout perturbation
            indices = np.arange(n)
            theta = 0.5 * np.sqrt(indices + 1) * 2 * np.pi
            radius_spiral = 0.4 * np.sqrt((indices + 1) / n)
            init_X = 0.5 + radius_spiral * np.cos(theta)
            init_Y = 0.5 + radius_spiral * np.sin(theta)
            init_X = np.clip(init_X, 0.05, 0.95)
            init_Y = np.clip(init_Y, 0.05, 0.95)
            init_R = np.full(n, 0.04)
        elif attempt == 3:
            # Concentric / circular layout perturbation
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            init_X = 0.5 + 0.32 * np.cos(angles)
            init_Y = 0.5 + 0.32 * np.sin(angles)
            init_R = np.full(n, 0.045)
        elif attempt == 4:
            # Dense jittered hexagonal layout
            k_hex = int(np.ceil(np.sqrt(n)))
            gx = np.linspace(0.1, 0.9, k_hex)
            gy = np.linspace(0.1, 0.9, k_hex)
            gxx, gyy = np.meshgrid(gx, gy)
            gcoords = np.column_stack([gxx.ravel(), gyy.ravel()])[:n]
            gcoords[:, 0] += np.where(np.arange(n) % 2 == 0, 0.02, -0.02)
            init_X = np.clip(gcoords[:, 0], 0.05, 0.95)
            init_Y = np.clip(gcoords[:, 1], 0.05, 0.95)
            init_R = np.full(n, 0.05)
        else:
            init_X = np.clip(best_centers[:, 0] + rng.uniform(-0.12, 0.12, n), 0.02, 0.98)
            init_Y = np.clip(best_centers[:, 1] + rng.uniform(-0.12, 0.12, n), 0.02, 0.98)
            init_R = np.full(n, 0.02 + rng.uniform(0, 0.04))

        x0 = np.concatenate([init_X, init_Y, init_R])

        maxiter = 600 if attempt < 5 else 400
        try:
            res = minimize(pack_score, x0, method='SLSQP', bounds=bounds, constraints=cons,
                           options={'maxiter': maxiter, 'ftol': 1e-9, 'disp': False})
            if res.success or res.fun < -best_score:
                current_score = -res.fun
                if current_score > best_score:
                    sol = res.x
                    c_cand = np.column_stack((sol[:n], sol[n:2*n]))
                    r_cand = sol[2*n:]
                    
                    # Validate strictly
                    valid = True
                    for i in range(n):
                        ri = r_cand[i]
                        xi, yi = c_cand[i]
                        if ri <= 0 or xi < ri - 1e-9 or xi > 1 - ri + 1e-9 or yi < ri - 1e-9 or yi > 1 - ri + 1e-9:
                            valid = False
                            break
                        for j in range(i + 1, n):
                            if np.hypot(xi - c_cand[j, 0], yi - c_cand[j, 1]) < ri + r_cand[j] - 1e-7:
                                valid = False
                                break
                        if not valid:
                            break
                    if valid:
                        best_score = current_score
                        best_centers = c_cand
                        best_radii = r_cand
        except Exception:
            pass

    # Multi-pass greedy push and relaxation phase to aggressively expand and resolve any gaps
    for _ in range(40):
        if time.perf_counter() - start_time > 0.95 * time_budget:
            break
        improved = False
        for i in range(n):
            xi, yi = best_centers[i]
            max_r = min(xi, 1 - xi, yi, 1 - yi)
            for j in range(n):
                if i == j:
                    continue
                d = np.hypot(xi - best_centers[j, 0], yi - best_centers[j, 1])
                max_r = min(max_r, d - best_radii[j])
            if max_r > best_radii[i] + 1e-10:
                best_radii[i] = max_r - 1e-11
                improved = True
        
        # Gentle repulsive relaxation to help unblock tight spots
        for i in range(n):
            for j in range(i + 1, n):
                xi, yi = best_centers[i]
                xj, yj = best_centers[j]
                d = np.hypot(xi - xj, yi - yj)
                min_d = best_radii[i] + best_radii[j]
                if d < min_d + 1e-7:
                    overlap = (min_d - d + 1e-9)
                    if d > 1e-8:
                        nx, ny = (xj - xi) / d, (yj - yi) / d
                        shift = overlap * 0.1
                        best_centers[i, 0] = np.clip(best_centers[i, 0] - nx * shift, best_radii[i], 1 - best_radii[i])
                        best_centers[i, 1] = np.clip(best_centers[i, 1] - ny * shift, best_radii[i], 1 - best_radii[i])
                        best_centers[j, 0] = np.clip(best_centers[j, 0] + nx * shift, best_radii[j], 1 - best_radii[j])
                        best_centers[j, 1] = np.clip(best_centers[j, 1] + ny * shift, best_radii[j], 1 - best_radii[j])
                        improved = True
        if not improved:
            break

    # Final safety shrinkage and clipping to guarantee strict tolerance compliance
    best_radii = np.maximum(1e-6, best_radii - 2e-7)
    for i in range(n):
        xi, yi = best_centers[i]
        ri = best_radii[i]
        best_centers[i, 0] = np.clip(xi, ri, 1 - ri)
        best_centers[i, 1] = np.clip(yi, ri, 1 - ri)

    for i in range(n):
        for j in range(i + 1, n):
            xi, yi = best_centers[i]
            xj, yj = best_centers[j]
            d = np.hypot(xi - xj, yi - yj)
            min_d = best_radii[i] + best_radii[j]
            if d < min_d - 1e-11:
                diff = (min_d - d) / 2.0 + 1e-10
                best_radii[i] = max(1e-6, best_radii[i] - diff)
                best_radii[j] = max(1e-6, best_radii[j] - diff)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
