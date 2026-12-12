"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal-ish layout
        centers = []
        rows = 5
        cols = 6
        for r_idx in range(rows):
            y = (r_idx + 0.5) / rows
            num_in_row = cols if r_idx % 2 == 0 else cols - 1
            for c_idx in range(num_in_row):
                x = (c_idx + (0.5 if r_idx % 2 != 0 else 0) + 0.5) / cols
                if x - 0.05 >= 0 and x + 0.05 <= 1 and y - 0.05 >= 0 and y + 0.05 <= 1:
                    centers.append([x, y])
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        centers = np.array(centers[:n])
        radii = np.full(n, 0.05)
        layouts.append((centers, radii))
        
        # 2. Corner-focused layout with smaller center circles
        centers = []
        # 4 corners, 4 edges, center
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        edges = [[0.5, 0.15], [0.15, 0.5], [0.85, 0.5], [0.5, 0.85]]
        inner = [[0.5, 0.5], [0.35, 0.35], [0.65, 0.35], [0.35, 0.65], [0.65, 0.65]]
        all_pts = corners + edges + inner
        while len(all_pts) < n:
            all_pts.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(all_pts[:n])
        radii = np.ones(n) * 0.05
        # make corners bigger
        for i in range(4):
            radii[i] = 0.12
        layouts.append((centers, radii))
        
        # 3. Random valid-ish start
        np.random.seed(42)
        centers = np.random.uniform(0.1, 0.9, size=(n, 2))
        radii = np.full(n, 0.03)
        layouts.append((centers, radii))
        
        return layouts

    def pack_loss(x, n):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def pack_constraints(x, n):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Boundary constraints: r_i <= c_i_x <= 1 - r_i, r_i <= c_i_y <= 1 - r_i
        # i.e., c_i_x - r_i >= 0, 1 - r_i - c_i_x >= 0
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 0])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 1])
            cons.append(radii[i] - 1e-4) # min radius
            
        # Distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
                
        return np.array(cons)

    best_score = -1.0
    best_packing = None
    
    layouts = get_initial_layouts(n)
    
    # Add some perturbed versions
    for _ in range(3):
        c, r = layouts[0]
        c_p = c + np.random.normal(0, 0.02, c.shape)
        c_p = np.clip(c_p, 0.1, 0.9)
        layouts.append((c_p, r.copy()))

    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = np.concatenate([c_init.flatten(), r_init])
        
        # Bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r
            
        try:
            res = minimize(
                pack_loss,
                x0,
                args=(n,),
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': pack_constraints, 'args': (n,)},
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    centers = res.x[:2*n].reshape((n, 2))
                    radii = res.x[2*n:]
                    
                    # Ensure absolute validity by minor shrinkage
                    valid = True
                    for i in range(n):
                        if radii[i] <= 0:
                            valid = False
                        if centers[i, 0] < radii[i] or centers[i, 0] > 1 - radii[i]:
                            valid = False
                        if centers[i, 1] < radii[i] or centers[i, 1] > 1 - radii[i]:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-9:
                                valid = False
                                
                    if valid and score > best_score:
                        best_score = score
                        best_packing = (centers.copy(), radii.copy())
        except Exception:
            continue

    if best_packing is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)
    else:
        # Post-process: shrink slightly to guarantee strict feasibility under 1e-9 tolerance
        centers, radii = best_packing
        for _ in range(5):
            radii *= 0.9999
            for i in range(n):
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
