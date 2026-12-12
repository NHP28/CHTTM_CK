"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
"""Improved circle packing program with better initial layouts, analytical gradients, and enhanced SLSQP optimization."""

import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal-ish lattice layout with optimized spacing
        centers = []
        rows = 5
        cols = 6
        for r_idx in range(rows):
            y = 0.08 + r_idx * 0.2
            num_in_row = cols if r_idx % 2 == 0 else cols - 1
            for c_idx in range(num_in_row):
                x = (0.08 + c_idx * 0.18) if r_idx % 2 == 0 else (0.17 + c_idx * 0.18)
                if 0.05 <= x <= 0.95 and 0.05 <= y <= 0.95:
                    centers.append([x, y])
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        centers = np.array(centers[:n])
        radii = np.full(n, 0.055)
        layouts.append((centers, radii))
        
        # 2. Corner-focused hierarchical layout with tuned radii
        corners = [[0.16, 0.16], [0.84, 0.16], [0.16, 0.84], [0.84, 0.84]]
        edges = [[0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88], [0.30, 0.12], [0.70, 0.12], [0.12, 0.30], [0.12, 0.70], [0.88, 0.30], [0.88, 0.70], [0.30, 0.88], [0.70, 0.88]]
        inner = [[0.5, 0.5], [0.34, 0.34], [0.66, 0.34], [0.34, 0.66], [0.66, 0.66], [0.5, 0.32], [0.5, 0.68], [0.32, 0.5], [0.68, 0.5]]
        all_pts = corners + edges + inner
        while len(all_pts) < n:
            all_pts.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        centers = np.array(all_pts[:n])
        radii = np.ones(n) * 0.04
        for i in range(4):
            radii[i] = 0.16 # larger in corners
        for i in range(4, 16):
            radii[i] = 0.075 # medium on edges
        layouts.append((centers, radii))
        
        # 3. Concentric ring + center layout
        centers = [[0.5, 0.5]]
        radii = [0.085]
        for i in range(6):
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.22 * np.cos(angle), 0.5 + 0.22 * np.sin(angle)])
            radii.append(0.07)
        for i in range(12):
            angle = i * 2 * np.pi / 12
            centers.append([0.5 + 0.40 * np.cos(angle), 0.5 + 0.40 * np.sin(angle)])
            radii.append(0.055)
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii.append(0.04)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # 4. Asymmetric random-seeded layouts for diversity (multiple seeds)
        for seed_val in [1337, 2024, 7, 42, 99, 123, 2025, 314]:
            np.random.seed(seed_val)
            centers = np.random.uniform(0.15, 0.85, size=(n, 2))
            radii = np.random.uniform(0.03, 0.10, size=n)
            layouts.append((centers, radii))
        
        return layouts

    def pack_loss(x, n):
        radii = x[2*n:]
        return -np.sum(radii)

    def pack_loss_grad(x, n):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    def pack_constraints(x, n):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        num_box = 5 * n
        num_pairs = n * (n - 1) // 2
        cons = np.empty(num_box + num_pairs)
        
        idx = 0
        for i in range(n):
            cons[idx] = centers[i, 0] - radii[i]; idx += 1
            cons[idx] = 1.0 - radii[i] - centers[i, 0]; idx += 1
            cons[idx] = centers[i, 1] - radii[i]; idx += 1
            cons[idx] = 1.0 - radii[i] - centers[i, 1]; idx += 1
            cons[idx] = radii[i] - 0.005; idx += 1
            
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
        
        num_box = 5 * n
        num_pairs = n * (n - 1) // 2
        dim = 3 * n
        jac = np.zeros((num_box + num_pairs, dim))
        
        idx = 0
        for i in range(n):
            # x_i - r_i >= 0
            jac[idx, 2*i] = 1.0
            jac[idx, 2*n + i] = -1.0
            idx += 1
            
            # 1 - r_i - x_i >= 0
            jac[idx, 2*i] = -1.0
            jac[idx, 2*n + i] = -1.0
            idx += 1
            
            # y_i - r_i >= 0
            jac[idx, 2*i + 1] = 1.0
            jac[idx, 2*n + i] = -1.0
            idx += 1
            
            # 1 - r_i - y_i >= 0
            jac[idx, 2*i + 1] = -1.0
            jac[idx, 2*n + i] = -1.0
            idx += 1
            
            # r_i - 0.005 >= 0
            jac[idx, 2*n + i] = 1.0
            idx += 1
            
        for i in range(n):
            ci = centers[i]
            ri = radii[i]
            for j in range(i + 1, n):
                cj = centers[j]
                rj = radii[j]
                diff = ci - cj
                dist = np.sqrt(np.dot(diff, diff))
                if dist < 1e-12:
                    unit = np.array([1.0, 0.0])
                else:
                    unit = diff / dist
                    
                # derivative wrt center i (x, y)
                jac[idx, 2*i] = unit[0]
                jac[idx, 2*i+1] = unit[1]
                # derivative wrt center j (x, y)
                jac[idx, 2*j] = -unit[0]
                jac[idx, 2*j+1] = -unit[1]
                # derivative wrt radii i and j
                jac[idx, 2*n + i] = -1.0
                jac[idx, 2*n + j] = -1.0
                idx += 1
                
        return jac

    best_score = -1.0
    best_packing = None
    
    layouts = get_initial_layouts(n)
    
    # Add diverse perturbed versions of layouts to explore basins thoroughly
    base_layouts = list(layouts)
    for c, r in base_layouts:
        for _ in range(4):
            c_p = c + np.random.normal(0, 0.02, c.shape)
            c_p = np.clip(c_p, 0.05, 0.95)
            r_p = np.clip(r + np.random.normal(0, 0.008, r.shape), 0.01, 0.35)
            layouts.append((c_p, r_p))

    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.92:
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
                jac=pack_loss_grad,
                constraints={'type': 'ineq', 'fun': pack_constraints, 'jac': pack_constraints_jac, 'args': (n,)},
                bounds=bounds,
                options={'maxiter': 1000, 'ftol': 1e-11}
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
        # Guarantee strict validity under 1e-9 tolerance by precise shrinking and clipping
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
                        factor = d / sum_r * 0.999999995
                        radii[i] *= factor
                        radii[j] *= factor
                        changed = True
            if not changed:
                break
        # Final safety scale down
        radii *= 0.999999999

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
