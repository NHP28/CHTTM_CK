"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        tol = 1e-9
        if np.any(radii <= 0) or np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        if np.any(centers - radii < -tol) or np.any(centers + radii > 1 + tol):
            return False
        n_c = len(centers)
        for i in range(n_c):
            for j in range(i + 1, n_c):
                dist = np.linalg.norm(centers[i] - centers[j])
                if dist < radii[i] + radii[j] - tol:
                    return False
        return True

    def make_valid(centers, radii):
        # Shrink/nudge radii to be strictly valid
        tol = 1e-8
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        n_c = len(centers)
        for _ in range(5):
            changed = False
            for i in range(n_c):
                # Bounds check
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                for j in range(i + 1, n_c):
                    d = np.linalg.norm(centers[i] - centers[j])
                    r_sum = radii[i] + radii[j]
                    if d < r_sum:
                        scale = d / r_sum * (1 - 1e-7)
                        radii[i] *= scale
                        radii[j] *= scale
                        changed = True
            if not changed:
                break
        return centers, radii

    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Grid with varying sizes (larger near corners/edges)
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / (k + 0.5)
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) >= n:
                    break
                x = (i + 0.5) / k
                y = (j + 0.5) / k
                # Distinguish corner/edge/center
                dist_edge = min(x, 1-x, y, 1-y)
                r = r_base * (1.2 if dist_edge < 0.25 else 0.9)
                centers.append([x, y])
                radii.append(r)
        if len(centers) < n:
            while len(centers) < n:
                centers.append([0.5, 0.5])
                radii.append(r_base)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # Layout 2: Hexagonal-ish packing
        centers = []
        radii = []
        row = 0
        y = 0.1
        while len(centers) < n and y <= 0.9:
            x_offset = 0.05 if row % 2 == 0 else 0.12
            x = x_offset
            while len(centers) < n and x <= 0.95:
                centers.append([x, y])
                radii.append(0.08)
                x += 0.18
            y += 0.15
            row += 1
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii.append(0.06)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # Layout 3: Random valid-ish start
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.full(n, 0.06)
        layouts.append((centers, radii))
        
        return layouts

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts(n)
    
    # Add perturbed versions
    extra_layouts = []
    for c, r in layouts:
        for _ in range(3):
            c_pert = np.clip(c + np.random.normal(0, 0.02, c.shape), 0.1, 0.9)
            r_pert = np.clip(r * np.random.uniform(0.8, 1.2, r.shape), 0.02, 0.2)
            extra_layouts.append((c_pert, r_pert))
    layouts.extend(extra_layouts)

    for centers_init, radii_init0 in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        x0 = np.hstack([centers_init.flatten(), radii_init0])

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        # Constraints
        # 1. Containment: r <= x <= 1-r, r <= y <= 1-r -> x - r >= 0, 1 - r - x >= 0
        constraints = []
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda var, idx=i: var[2*n + idx] - var[2*idx]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda var, idx=i: 1.0 - var[2*idx] - var[2*n + idx]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda var, idx=i: var[2*n + idx] - var[2*idx + 1]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda var, idx=i: 1.0 - var[2*idx + 1] - var[2*n + idx]})

        # 2. Non-overlap: dist(i, j) >= r_i + r_j -> dist^2 >= (r_i + r_j)^2
        for i in range(n):
            for j in range(i + 1, n):
                def overlap_constraint(var, idx1=i, idx2=j):
                    xi, yi = var[2*idx1], var[2*idx1+1]
                    xj, yj = var[2*idx2], var[2*idx2+1]
                    ri, rj = var[2*n+idx1], var[2*n+idx2]
                    dx = xi - xj
                    dy = yi - yj
                    return dx*dx + dy*dy - (ri + rj)**2
                constraints.append({'type': 'ineq', 'fun': overlap_constraint})

        # Objective: maximize sum of radii -> minimize negative sum
        def objective(var):
            return -np.sum(var[2*n:])

        try:
            res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints,
                           options={'maxiter': 100, 'ftol': 1e-6})
            if res.success or res.fun < 0:
                cur_centers = res.x[:2*n].reshape((n, 2))
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = make_valid(cur_centers, cur_radii)
                if is_valid(cur_centers, cur_radii):
                    score = np.sum(cur_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = cur_centers.copy()
                        best_radii = cur_radii.copy()
        except Exception:
            continue

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to simple valid grid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
