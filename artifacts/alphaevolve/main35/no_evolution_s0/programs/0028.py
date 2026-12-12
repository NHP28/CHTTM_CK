"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        req = radii[:, None] + radii[None, :]
        if np.any(dist < req - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink/grow radii to satisfy constraints
        # First containment
        radii = np.minimum(radii, centers[:, 0])
        radii = np.minimum(radii, 1.0 - centers[:, 0])
        radii = np.minimum(radii, centers[:, 1])
        radii = np.minimum(radii, 1.0 - centers[:, 1])
        
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        sum_r = radii[:, None] + radii[None, :]
        viol = sum_r - dist
        np.fill_diagonal(viol, 0)
        max_viol = np.max(viol, axis=1)
        if np.any(max_viol > 0):
            # scale down radii that overlap
            factor = 1.0
            for _ in range(5):
                diff = centers[:, None, :] - centers[None, :, :]
                dist = np.sqrt(np.sum(diff**2, axis=-1))
                np.fill_diagonal(dist, 0)
                # Simple iterative adjustment
                for i in range(n):
                    for j in range(i + 1, n):
                        d = np.linalg.norm(centers[i] - centers[j])
                        if d < radii[i] + radii[j]:
                            # reduce both proportionally
                            r_sum = radii[i] + radii[j]
                            if r_sum > 0:
                                ratio = d / r_sum
                                radii[i] *= ratio * 0.999
                                radii[j] *= ratio * 0.999
        return centers, np.maximum(radii, 1e-5)

    def generate_candidates():
        cands = []
        
        # Candidate 1: Hexagonal-ish grid with variable sizes (larger in center/corners)
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.15, 0.85, k)
        ys = np.linspace(0.15, 0.85, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        # Distribute radii: larger near center, smaller near edges
        d_center = np.linalg.norm(centers - 0.5, axis=1)
        radii = 0.12 - 0.08 * (d_center / 0.5)
        radii = np.clip(radii, 0.03, 0.15)
        if len(centers) < n:
            extra = np.random.uniform(0.2, 0.8, (n - len(centers), 2))
            centers = np.vstack([centers, extra])
            radii = np.concatenate([radii, np.full(n - len(centers), 0.05)])
        cands.append((centers[:n], radii[:n]))

        # Candidate 2: Concentric rings + center
        centers_list = [[0.5, 0.5]]
        radii_list = [0.12]
        num_rings = 2
        for ring in range(1, num_rings + 1):
            num_pts = 6 * ring
            r_val = 0.15 * ring
            for i in range(num_pts):
                angle = 2 * np.pi * i / num_pts
                x = 0.5 + r_val * np.cos(angle)
                y = 0.5 + r_val * np.sin(angle)
                if 0.05 <= x <= 0.95 and 0.05 <= y <= 0.95:
                    centers_list.append([x, y])
                    radii_list.append(0.08 / ring)
        while len(centers_list) < n:
            centers_list.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii_list.append(0.04)
        cands.append((np.array(centers_list[:n]), np.array(radii_list[:n])))

        # Candidate 3: Random diverse sizes
        centers = np.random.uniform(0.1, 0.9, (n, 2))
        radii = np.random.uniform(0.04, 0.12, n)
        cands.append((centers, radii))

        return cands

    best_centers, best_radii = None, None
    best_score = -1.0

    candidates = generate_candidates()
    
    # Also add a fallback simple grid packing
    k = int(np.ceil(np.sqrt(n)))
    r_grid = 0.4 / k
    c_grid = np.array([[(2 * i + 1) * (0.5/k), (2 * j + 1) * (0.5/k)] for i in range(k) for j in range(k)][:n])
    r_arr = np.full(n, r_grid)
    c_grid, r_arr = make_valid(c_grid, r_arr)
    candidates.append((c_grid, r_arr))

    for centers_init, radii_init0 in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.hstack([centers_init.ravel(), radii_init0])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            return -np.sum(x[2*n:])

        # Constraints
        constraints = []
        
        # 1. Containment: r <= x <= 1-r, r <= y <= 1-r
        for i in range(n):
            def c_xmin(x, i=i): return x[i] - x[2*n + i]
            def c_xmax(x, i=i): return 1.0 - x[i] - x[2*n + i]
            def c_ymin(x, i=i): return x[n + i] - x[2*n + i]
            def c_ymax(x, i=i): return 1.0 - x[n + i] - x[2*n + i]
            def r_pos(x, i=i): return x[2*n + i] - 1e-4
            
            constraints.append({'type': 'ineq', 'fun': c_xmin})
            constraints.append({'type': 'ineq', 'fun': c_xmax})
            constraints.append({'type': 'ineq', 'fun': c_ymin})
            constraints.append({'type': 'ineq', 'fun': c_ymax})
            constraints.append({'type': 'ineq', 'fun': r_pos})

        # 2. Non-overlap: dist >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def no_overlap(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    dist = np.sqrt(dx*dx + dy*dy)
                    return dist - (x[2*n + i] + x[2*n + j])
                constraints.append({'type': 'ineq', 'fun': no_overlap})

        # Bounds for variables
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints, bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-5})
            if res.success or res.fun < 0:
                centers_opt = np.column_stack([res.x[:n], res.x[n:2*n]])
                radii_opt = res.x[2*n:]
                centers_opt, radii_opt = make_valid(centers_opt, radii_opt)
                if is_valid(centers_opt, radii_opt):
                    sc = np.sum(radii_opt)
                    if sc > best_score:
                        best_score = sc
                        best_centers, best_radii = centers_opt, radii_opt
        except Exception:
            pass

    # If optimization failed or time ran out, use the best valid fallback
    if best_centers is None or not is_valid(best_centers, best_radii):
        best_centers, best_radii = c_grid, r_arr

    # Final polish / ensure exact validity
    best_centers, best_radii = make_valid(best_centers, best_radii)
    if not is_valid(best_centers, best_radii):
        best_centers, best_radii = c_grid, r_arr

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
