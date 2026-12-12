"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1.0 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1.0 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii if needed to satisfy constraints
        # Inter-circle
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        for i in range(n):
            for j in range(i + 1, n):
                s = radii[i] + radii[j]
                if dist[i, j] < s:
                    factor = dist[i, j] / s
                    radii[i] *= factor * 0.9999
                    radii[j] *= factor * 0.9999
        # Boundary
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1.0 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1.0 - centers[:, 1])
        radii = np.maximum(radii, 1e-5)
        return centers, radii

    def get_initial_guesses():
        guesses = []
        
        # 1. Perturbed hexagonal grid
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        pts = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        rads = np.full(n, 0.5 / k * 0.8)
        guesses.append((pts, rads))

        # 2. Corner/Edge biased + random center
        pts = np.random.uniform(0.15, 0.85, size=(n, 2))
        # Place some specifically near corners
        if n >= 4:
            pts[0] = [0.1, 0.1]
            pts[1] = [0.9, 0.1]
            pts[2] = [0.1, 0.9]
            pts[3] = [0.9, 0.9]
        rads = np.random.uniform(0.03, 0.08, size=n)
        guesses.append((pts, rads))

        # 3. Concentric rings / spiral
        theta = np.linspace(0, 4 * np.pi, n)
        r_spiral = np.linspace(0.05, 0.42, n)
        x = 0.5 + r_spiral * np.cos(theta)
        y = 0.5 + r_spiral * np.sin(theta)
        pts = np.column_stack([x, y])
        pts = np.clip(pts, 0.1, 0.9)
        rads = np.full(n, 0.05)
        guesses.append((pts, rads))

        return guesses

    best_centers = None
    best_radii = None
    best_score = -1.0

    guesses = get_initial_guesses()

    # Optimization function
    def objective(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def constraint_bounds(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        # r <= x <= 1 - r  =>  x - r >= 0, 1 - r - x >= 0
        c1 = centers[:, 0] - radii
        c2 = 1.0 - centers[:, 0] - radii
        c3 = centers[:, 1] - radii
        c4 = 1.0 - centers[:, 1] - radii
        c5 = radii - 1e-4
        return np.concatenate([c1, c2, c3, c4, c5])

    def constraint_overlaps(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-12)
        res = []
        for i in range(n):
            for j in range(i + 1, n):
                res.append(dist[i, j] - (radii[i] + radii[j]))
        return np.array(res)

    # SLSQP constraints dict
    cons = [
        {'type': 'ineq', 'fun': constraint_bounds},
        {'type': 'ineq', 'fun': constraint_overlaps}
    ]

    for pts, rads in guesses:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        
        pts, rads = make_valid(pts, rads)
        x0 = np.concatenate([pts.ravel(), rads])
        
        try:
            res = minimize(
                objective, 
                x0, 
                method='SLSQP', 
                constraints=cons, 
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                sol = res.x
                c_sol = sol[:2*n].reshape((n, 2))
                r_sol = sol[2*n:]
                c_sol, r_sol = make_valid(c_sol, r_sol)
                if is_valid(c_sol, r_sol):
                    score = np.sum(r_sol)
                    if score > best_score:
                        best_score = score
                        best_centers = c_sol
                        best_radii = r_sol
        except Exception:
            pass

    # Fallback if nothing optimized successfully
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    # Final polish / safety margin shrink
    best_radii *= 0.99999
    best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
