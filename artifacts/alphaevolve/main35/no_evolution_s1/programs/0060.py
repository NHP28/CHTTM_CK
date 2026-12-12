"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-ish grid with varied sizes (larger near center or edges)
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        # Size gradient: smaller near center, larger near corners/edges or vice-versa
        d_center = np.sqrt((centers[:, 0] - 0.5)**2 + (centers[:, 1] - 0.5)**2)
        radii = np.clip(0.08 + 0.05 * d_center, 0.03, 0.15)[:n]
        layouts.append((centers, radii))
        
        # Layout 2: Concentric circles + center
        centers_list = [[0.5, 0.5]]
        radii_list = [0.12]
        num_rings = 2
        ring_n = [8, 16]
        for ring_idx, rn in enumerate(ring_n):
            if len(centers_list) >= n:
                break
            radius_ring = 0.22 * (ring_idx + 1)
            for i in range(rn):
                if len(centers_list) >= n:
                    break
                angle = 2 * np.pi * i / rn
                centers_list.append([0.5 + radius_ring * np.cos(angle), 0.5 + radius_ring * np.sin(angle)])
                radii_list.append(0.08)
        while len(centers_list) < n:
            centers_list.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii_list.append(0.05)
        layouts.append((np.array(centers_list[:n]), np.array(radii_list[:n])))
        
        # Layout 3: Random valid-ish start with jitter
        np.random.seed(42)
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii = np.full(n, 0.06)
        layouts.append((centers, radii))
        
        return layouts

    def make_valid(centers, radii):
        # Clip centers to valid domain
        radii = np.maximum(radii, 1e-4)
        for i in range(n):
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
        
        # Shrink radii if overlaps occur
        for _ in range(15):
            changed = False
            for i in range(n):
                # Box constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        if d > 1e-8:
                            factor = d / (radii[i] + radii[j])
                            radii[i] *= factor * 0.99
                            radii[j] *= factor * 0.99
                            changed = True
            if not radii_valid(centers, radii):
                radii *= 0.95
            if not changed:
                break
        return centers, radii

    def radii_valid(centers, radii):
        for i in range(n):
            if radii[i] <= 0:
                return False
            if centers[i, 0] - radii[i] < -1e-9 or centers[i, 0] + radii[i] > 1.0 + 1e-9:
                return False
            if centers[i, 1] - radii[i] < -1e-9 or centers[i, 1] + radii[i] > 1.0 + 1e-9:
                return False
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-9:
                    return False
        return True

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = get_initial_layouts(n)
    
    # Add perturbed versions
    extra_layouts = []
    for c, r in layouts:
        for _ in range(3):
            c_pert = c + np.random.normal(0, 0.02, c.shape)
            r_pert = r * np.random.uniform(0.9, 1.1, r.shape)
            extra_layouts.append(make_valid(c_pert, r_pert))
    layouts.extend(extra_layouts)

    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        centers, radii = make_valid(centers, radii)
        
        # Flatten: [x0, y0, ..., xn-1, yn-1, r0, ..., rn-1]
        x0 = np.concatenate([centers.ravel(), radii])
        
        def objective(x):
            return -np.sum(x[2*n:])

        # Constraints
        cons = []
        # Box constraints for each circle i:
        # x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        for i in range(n):
            def c_xmin(x, i=i): return x[2*i] - x[2*n+i]
            def c_xmax(x, i=i): return 1.0 - x[2*i] - x[2*n+i]
            def c_ymin(x, i=i): return x[2*i+1] - x[2*n+i]
            def c_ymax(x, i=i): return 1.0 - x[2*i+1] - x[2*n+i]
            cons.extend([
                {'type': 'ineq', 'fun': c_xmin},
                {'type': 'ineq', 'fun': c_xmax},
                {'type': 'ineq', 'fun': c_ymin},
                {'type': 'ineq', 'fun': c_ymax}
            ])
            
        # Pairwise distance constraints: dist(i, j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def c_dist(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n+i] + x[2*n+j])
                cons.append({'type': 'ineq', 'fun': c_dist})

        # Bounds: radii > 0, centers in [0, 1]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if radii_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
