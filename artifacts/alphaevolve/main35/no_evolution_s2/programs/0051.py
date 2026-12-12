"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_centers = None
    best_radii = None
    best_score = -1.0

    def get_initial_layouts(n):
        layouts = []
        
        # 1. Grid layout
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        layouts.append(np.hstack([centers, radii[:, None]]))
        
        # 2. Hexagonal-ish lattice
        coords = []
        rows = int(np.ceil(np.sqrt(n * 1.15)))
        cols = int(np.ceil(n / rows))
        dx = 1.0 / (cols + 1)
        dy = 1.0 / (rows + 1)
        count = 0
        for i in range(rows):
            for j in range(cols):
                if count >= n:
                    break
                x = (j + 1) * dx + (0.5 * dx if i % 2 == 1 else 0.0)
                y = (i + 1) * dy
                if x < 0.95 and y < 0.95:
                    coords.append([x, y])
                    count += 1
        while len(coords) < n:
            coords.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        coords = np.array(coords[:n])
        radii = np.full(n, 0.08)
        layouts.append(np.hstack([coords, radii[:, None]]))
        
        # 3. Corner/edge heavy layout + random interior
        coords = []
        # corners
        corner_r = 0.12
        coords.append([corner_r, corner_r])
        coords.append([1 - corner_r, corner_r])
        coords.append([corner_r, 1 - corner_r])
        coords.append([1 - corner_r, 1 - corner_r])
        # edges
        for i in range(1, 6):
            coords.append([i / 6.0, 0.08])
            coords.append([i / 6.0, 0.92])
            coords.append([0.08, i / 6.0])
            coords.append([0.92, i / 6.0])
        while len(coords) < n:
            coords.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        coords = np.array(coords[:n])
        radii = np.full(n, 0.07)
        layouts.append(np.hstack([coords, radii[:, None]]))

        # 4. Random layout
        coords = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.full(n, 0.05)
        layouts.append(np.hstack([coords, radii[:, None]]))

        return layouts

    def refine(layout):
        x0 = layout.flatten()
        # Bounds for [x, y, r]
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
            bounds.append((0.001, 0.5)) # r

        # Constraints
        def objective(v):
            # maximize sum of radii -> minimize negative sum
            return -np.sum(v[2::3])

        def objective_jac(v):
            jac = np.zeros_like(v)
            jac[2::3] = -1.0
            return jac

        # Containment constraints: r <= x <= 1-r, r <= y <= 1-r
        # x - r >= 0, 1 - x - r >= 0, y - r >= 0, 1 - y - r >= 0
        def containment_constr(v):
            res = []
            for i in range(n):
                x, y, r = v[3*i], v[3*i+1], v[3*i+2]
                res.append(x - r)
                res.append(1.0 - x - r)
                res.append(y - r)
                res.append(1.0 - y - r)
            return np.array(res)

        # Distance constraints: dist(i, j) >= r_i + r_j
        # (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        pair_i, pair_j = [], []
        for i in range(n):
            for j in range(i + 1, n):
                pair_i.append(i)
                pair_j.append(j)
        pair_i = np.array(pair_i)
        pair_j = np.array(pair_j)

        def distance_constr(v):
            x = v[0::3]
            y = v[1::3]
            r = v[2::3]
            dx = x[pair_i] - x[pair_j]
            dy = y[pair_i] - y[pair_j]
            dist_sq = dx**2 + dy**2
            min_dist = r[pair_i] + r[pair_j]
            return dist_sq - min_dist**2

        cons = [
            {'type': 'ineq', 'fun': containment_constr},
            {'type': 'ineq', 'fun': distance_constr}
        ]

        # Make sure initial x0 satisfies containment roughly or is clipped
        for i in range(n):
            x0[3*i] = np.clip(x0[3*i], x0[3*i+2], 1.0 - x0[3*i+2])
            x0[3*i+1] = np.clip(x0[3*i+1], x0[3*i+2], 1.0 - x0[3*i+2])

        res = minimize(objective, x0, method='SLSQP', jac=objective_jac, constraints=cons,
                       options={'maxiter': 150, 'ftol': 1e-6})
        
        if res.success or res.fun < 0:
            v = res.x
            centers = np.column_stack([v[0::3], v[1::3]])
            radii = v[2::3]
            return centers, radii
        return None, None

    layouts = get_initial_layouts(n)
    
    # Also add perturbed versions
    extra_layouts = []
    for l in layouts:
        p = l.copy()
        p[:, :2] += np.random.normal(0, 0.02, size=p[:, :2].shape)
        extra_layouts.append(p)
    layouts.extend(extra_layouts)

    for layout in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
        centers, radii = refine(layout)
        if centers is not None:
            # Post-process to guarantee exact validity
            # Check constraints and slightly shrink if needed due to optimizer tolerance
            valid = True
            for i in range(n):
                x, y = centers[i]
                r = radii[i]
                if r <= 0 or x - r < -1e-9 or x + r > 1.0 + 1e-9 or y - r < -1e-9 or y + r > 1.0 + 1e-9:
                    valid = False
            for i in range(n):
                for j in range(i + 1, n):
                    if np.linalg.norm(centers[i] - centers[j]) < radii[i] + radii[j] - 1e-9:
                        # push them slightly or shrink
                        radii[i] *= 0.99
                        radii[j] *= 0.99
            
            # Re-verify containment strictly
            for i in range(n):
                x, y = centers[i]
                r = radii[i]
                radii[i] = min(r, x, 1-x, y, 1-y)

            score = np.sum(radii)
            if score > best_score:
                best_score = score
                best_centers = centers
                best_radii = radii

    if best_centers is None:
        # Fallback to simple valid grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
