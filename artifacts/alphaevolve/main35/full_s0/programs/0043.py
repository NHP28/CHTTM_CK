"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        
        # 1. Enhanced Hexagonal lattice layout
        centers = []
        rows = 5
        cols = 6
        for r_idx in range(rows):
            y = 0.07 + r_idx * 0.21
            num_in_row = cols if r_idx % 2 == 0 else cols - 1
            for c_idx in range(num_in_row):
                x = (0.07 + c_idx * 0.175) if r_idx % 2 == 0 else (0.155 + c_idx * 0.175)
                if 0.03 <= x <= 0.97 and 0.03 <= y <= 0.97:
                    centers.append([x, y])
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        centers = np.array(centers[:n])
        radii = np.full(n, 0.075)
        layouts.append((centers, radii))
        
        # 2. Asymmetric multi-scale hierarchical layout
        centers = []
        corners = [[0.14, 0.14], [0.86, 0.14], [0.14, 0.86], [0.86, 0.86]]
        edges = [
            [0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88],
            [0.3, 0.12], [0.7, 0.12], [0.12, 0.3], [0.12, 0.7],
            [0.88, 0.3], [0.88, 0.7], [0.3, 0.88], [0.7, 0.88]
        ]
        inner = [
            [0.5, 0.5], [0.32, 0.32], [0.68, 0.32], [0.32, 0.68], [0.68, 0.68],
            [0.5, 0.3], [0.5, 0.7], [0.3, 0.5], [0.7, 0.5]
        ]
        all_pts = corners + edges + inner
        while len(all_pts) < n:
            all_pts.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(all_pts[:n])
        radii = np.ones(n) * 0.045
        for i in range(4):
            radii[i] = 0.162 # Large corner circles
        for i in range(4, 16):
            radii[i] = 0.092 # Medium edge circles
        layouts.append((centers, radii))
        
        # 3. Concentric multi-ring layout
        centers = [[0.5, 0.5]]
        radii = [0.09]
        for i in range(6):
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.22 * np.cos(angle), 0.5 + 0.22 * np.sin(angle)])
            radii.append(0.08)
        for i in range(12):
            angle = i * 2 * np.pi / 12 + 0.05
            centers.append([0.5 + 0.4 * np.cos(angle), 0.5 + 0.4 * np.sin(angle)])
            radii.append(0.068)
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii.append(0.045)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # 4. Randomized large-corner layout
        np.random.seed(42)
        centers = np.random.uniform(0.08, 0.92, size=(n, 2))
        radii = np.full(n, 0.058)
        for i in range(4):
            radii[i] = 0.155
        layouts.append((centers, radii))
        
        return layouts

    def pack_loss(x, n):
        radii = x[2*n:]
        return -np.sum(radii)

    def pack_constraints(x, n):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 0])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 1])
            cons.append(radii[i] - 0.005)
            
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
                
        return np.array(cons)

    best_score = -1.0
    best_packing = None
    
    layouts = get_initial_layouts(n)
    
    base_layouts = list(layouts)
    for c, r in base_layouts:
        for _ in range(8):
            c_p = c + np.random.normal(0, 0.01, c.shape)
            c_p = np.clip(c_p, 0.04, 0.96)
            r_p = np.clip(r + np.random.normal(0, 0.002, r.shape), 0.01, 0.29)
            layouts.append((c_p, r_p))

    for idx, (c_init, r_init) in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.88:
            break
            
        x0 = np.concatenate([c_init.flatten(), r_init])
        
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        for i in range(n):
            bounds.append((0.005, 0.38))
            
        try:
            res = minimize(
                pack_loss,
                x0,
                args=(n,),
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': pack_constraints, 'args': (n,)},
                bounds=bounds,
                options={'maxiter': 800, 'ftol': 1e-11}
            )
            
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    centers = res.x[:2*n].reshape((n, 2))
                    radii = res.x[2*n:]
                    
                    valid = True
                    for i in range(n):
                        if radii[i] <= 0:
                            valid = False
                        if centers[i, 0] < radii[i] - 1e-9 or centers[i, 0] > 1 - radii[i] + 1e-9:
                            valid = False
                        if centers[i, 1] < radii[i] - 1e-9 or centers[i, 1] > 1 - radii[i] + 1e-9:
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
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)
    else:
        centers, radii = best_packing
        for _ in range(40):
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    sum_r = radii[i] + radii[j]
                    if d < sum_r:
                        factor = d / sum_r * 0.999999999
                        radii[i] *= factor
                        radii[j] *= factor
                        changed = True
            if not changed:
                break
        radii *= 0.99999995

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
