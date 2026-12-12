"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal lattice layout with higher density/larger starting radii
        centers = []
        rows = 5
        cols = 6
        for r_idx in range(rows):
            y = 0.08 + r_idx * 0.20
            num_in_row = cols if r_idx % 2 == 0 else cols - 1
            for c_idx in range(num_in_row):
                x = (0.08 + c_idx * 0.18) if r_idx % 2 == 0 else (0.17 + c_idx * 0.18)
                if 0.04 <= x <= 0.96 and 0.04 <= y <= 0.96:
                    centers.append([x, y])
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        centers = np.array(centers[:n])
        radii = np.full(n, 0.07)
        layouts.append((centers, radii))
        
        # 2. Refined corner/edge/inner hierarchical layout optimized for 26 circles
        centers = []
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        edges = [
            [0.5, 0.13], [0.13, 0.5], [0.87, 0.5], [0.5, 0.87],
            [0.31, 0.13], [0.69, 0.13], [0.13, 0.31], [0.13, 0.69],
            [0.87, 0.31], [0.87, 0.69], [0.31, 0.87], [0.69, 0.87]
        ]
        inner = [
            [0.5, 0.5], [0.33, 0.33], [0.67, 0.33], [0.33, 0.67], [0.67, 0.67],
            [0.5, 0.31], [0.5, 0.69], [0.31, 0.5], [0.69, 0.5]
        ]
        all_pts = corners + edges + inner
        while len(all_pts) < n:
            all_pts.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(all_pts[:n])
        radii = np.ones(n) * 0.045
        for i in range(4):
            radii[i] = 0.158 # Large corner circles
        for i in range(4, 16):
            radii[i] = 0.088 # Medium edge circles
        layouts.append((centers, radii))
        
        # 3. Concentric ring + multi-scale layer
        centers = [[0.5, 0.5]]
        radii = [0.085]
        for i in range(6):
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.21 * np.cos(angle), 0.5 + 0.21 * np.sin(angle)])
            radii.append(0.075)
        for i in range(12):
            angle = i * 2 * np.pi / 12 + 0.08
            centers.append([0.5 + 0.39 * np.cos(angle), 0.5 + 0.39 * np.sin(angle)])
            radii.append(0.065)
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii.append(0.045)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # 4. Another random layout with varied corner seeding
        np.random.seed(2024)
        centers = np.random.uniform(0.1, 0.9, size=(n, 2))
        radii = np.full(n, 0.055)
        for i in range(4):
            radii[i] = 0.145
        layouts.append((centers, radii))
        
        return layouts

    def pack_loss(x, n):
        radii = x[2*n:]
        return -np.sum(radii)

    def pack_loss_jac(x, n):
        # x: [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        jac = np.zeros_like(x)
        jac[2*n:] = -1.0
        return jac

    def pack_constraints(x, n):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # Total constraints: 5*n (boundary + min radius) + n*(n-1)//2 (pairwise distances)
        num_cons = 5 * n + n * (n - 1) // 2
        cons = np.empty(num_cons)
        
        idx = 0
        for i in range(n):
            cx, cy = centers[i, 0], centers[i, 1]
            r = radii[i]
            cons[idx] = cx - r
            cons[idx+1] = 1.0 - r - cx
            cons[idx+2] = cy - r
            cons[idx+3] = 1.0 - r - cy
            cons[idx+4] = r - 0.005
            idx += 5
            
        for i in range(n):
            ci = centers[i]
            ri = radii[i]
            for j in range(i + 1, n):
                cj = centers[j]
                rj = radii[j]
                diff = ci - cj
                dist = np.sqrt(np.dot(diff, diff))
                cons[idx] = dist - (ri + rj)
                idx += 1
                
        return cons

    def pack_constraints_jac(x, n):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        num_cons = 5 * n + n * (n - 1) // 2
        num_vars = 3 * n
        jac = np.zeros((num_cons, num_vars))
        
        idx = 0
        for i in range(n):
            # cx - r >= 0
            jac[idx, 2*i] = 1.0
            jac[idx, 2*n + i] = -1.0
            # 1 - r - cx >= 0
            jac[idx+1, 2*i] = -1.0
            jac[idx+1, 2*n + i] = -1.0
            # cy - r >= 0
            jac[idx+2, 2*i+1] = 1.0
            jac[idx+2, 2*n + i] = -1.0
            # 1 - r - cy >= 0
            jac[idx+3, 2*i+1] = -1.0
            jac[idx+3, 2*n + i] = -1.0
            # r - 0.005 >= 0
            jac[idx+4, 2*n + i] = 1.0
            idx += 5
            
        for i in range(n):
            ci = centers[i]
            ri = radii[i]
            for j in range(i + 1, n):
                cj = centers[j]
                rj = radii[j]
                diff = ci - cj
                dist = np.sqrt(np.dot(diff, diff))
                if dist > 1e-12:
                    unit_diff = diff / dist
                else:
                    unit_diff = np.array([0.0, 0.0])
                
                # dist - (ri + rj) >= 0
                # wrt center i (ci): derivative of dist is unit_diff
                jac[idx, 2*i:2*i+2] = unit_diff
                # wrt center j (cj): derivative of dist is -unit_diff
                jac[idx, 2*j:2*j+2] = -unit_diff
                # wrt radii
                jac[idx, 2*n + i] = -1.0
                jac[idx, 2*n + j] = -1.0
                idx += 1
                
        return jac

    best_score = -1.0
    best_packing = None
    
    layouts = get_initial_layouts(n)
    
    # Add diverse perturbations to explore multiple basins within time limit
    base_layouts = list(layouts)
    for c, r in base_layouts:
        for _ in range(8):
            c_p = c + np.random.normal(0, 0.012, c.shape)
            c_p = np.clip(c_p, 0.05, 0.95)
            r_p = np.clip(r + np.random.normal(0, 0.0025, r.shape), 0.01, 0.28)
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
            bounds.append((0.005, 0.35))
            
        try:
            res = minimize(
                pack_loss,
                x0,
                args=(n,),
                method='SLSQP',
                jac=pack_loss_jac,
                constraints={'type': 'ineq', 'fun': pack_constraints, 'jac': pack_constraints_jac, 'args': (n,)},
                bounds=bounds,
                options={'maxiter': 600, 'ftol': 1e-10}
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
        # Guarantee strict validity under 1e-9 tolerance by precise iterative shrinking and clipping
        centers, radii = best_packing
        for _ in range(30):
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
        # Final safety scale down
        radii *= 0.99999995

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
