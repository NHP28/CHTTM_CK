"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def _get_constraints_and_bounds(n):
    bounds = []
    for _ in range(n):
        bounds.extend([(0.0, 1.0), (0.0, 1.0), (1e-4, 0.5)])

    def constraint_containment(vars):
        res = []
        for i in range(n):
            x, y, r = vars[3*i], vars[3*i+1], vars[3*i+2]
            res.append(x - r)
            res.append(1.0 - r - x)
            res.append(y - r)
            res.append(1.0 - r - y)
        return np.array(res)

    def constraint_overlap(vars):
        res = []
        coords = np.array([(vars[3*i], vars[3*i+1]) for i in range(n)])
        radii = np.array([vars[3*i+2] for i in range(n)])
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(coords[i] - coords[j])
                res.append(dist - (radii[i] + radii[j]))
        return np.array(res)

    constraints = [
        {'type': 'ineq', 'fun': constraint_containment},
        {'type': 'ineq', 'fun': constraint_overlap}
    ]
    return bounds, constraints


def _extract_arrays(vars, n):
    centers = np.zeros((n, 2))
    radii = np.zeros(n)
    for i in range(n):
        centers[i, 0] = vars[3*i]
        centers[i, 1] = vars[3*i+1]
        radii[i] = vars[3*i+2]
    return centers, radii


def _repair_and_validate(centers, radii, n):
    centers = np.clip(centers, 0.05, 0.95)
    radii = np.clip(radii, 1e-4, 0.5)
    
    # Enforce containment strictly
    for i in range(n):
        r = radii[i]
        centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
        centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)

    # Resolve overlaps greedily
    for _ in range(5):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                diff = centers[i] - centers[j]
                dist = np.linalg.norm(diff)
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    changed = True
                    if dist < 1e-8:
                        dir = np.array([1.0, 0.0])
                    else:
                        dir = diff / dist
                    overlap = min_dist - dist
                    centers[i] += 0.5 * overlap * dir
                    centers[j] -= 0.5 * overlap * dir
        # Re-apply containment
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
        if not changed:
            break

    # Scale down radii slightly to ensure strict validity
    for i in range(n):
        r = radii[i]
        r = min(r, centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
        radii[i] = max(1e-4, r * 0.999)

    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centers[i] - centers[j])
            min_dist = radii[i] + radii[j]
            if dist < min_dist:
                scale = (dist / min_dist) * 0.99
                radii[i] *= scale
                radii[j] *= scale

    return centers, radii


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate initial diverse layouts
    layouts = []
    
    # Layout 1: Grid with varying sizes (larger corners/edges)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    centers_1 = []
    radii_1 = []
    for i in range(k):
        for j in range(k):
            if len(centers_1) >= n:
                continue
            x = (i + 0.5) / k
            y = (j + 0.5) / k
            # Make corners/edges slightly larger or smaller for variety
            r = r_base * (1.2 if (i in (0, k-1) or j in (0, k-1)) else 0.8)
            centers_1.append([x, y])
            radii_1.append(r)
    layouts.append((np.array(centers_1[:n]), np.array(radii_1[:n])))

    # Layout 2: Concentric rings or spiral-ish
    centers_2 = []
    radii_2 = []
    # Corners
    corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
    for c in corners:
        if len(centers_2) < n:
            centers_2.append(c)
            radii_2.append(0.12)
    # Fill remaining randomly
    rng = np.random.default_State = np.random.default_rng(42)
    while len(centers_2) < n:
        pt = rng.uniform(0.2, 0.8, 2)
        centers_2.append(pt)
        radii_2.append(0.06)
    layouts.append((np.array(centers_2), np.array(radii_2)))

    # Layout 3: Hexagonal packing approximation
    centers_3 = []
    radii_3 = []
    y_row = 0.1
    while len(centers_3) < n and y_row <= 0.9:
        x_row = 0.1 if (int(y_row * 20) % 2 == 0) else 0.2
        while len(centers_3) < n and x_row <= 0.9:
            centers_3.append([x_row, y_row])
            radii_3.append(0.05)
            x_row += 0.18
        y_row += 0.15
    while len(centers_3) < n:
        centers_3.append(rng.uniform(0.1, 0.9, 2))
        radii_3.append(0.04)
    layouts.append((np.array(centers_3[:n]), np.array(radii_3[:n])))

    best_packing = None
    best_score = -1.0

    bounds, constraints = _get_constraints_and_bounds(n)

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        centers_init, radii_init = _repair_and_validate(centers_init, radii_init, n)
        
        x0 = np.zeros(3 * n)
        for i in range(n):
            x0[3*i] = centers_init[i, 0]
            x0[3*i+1] = centers_init[i, 1]
            x0[3*i+2] = radii_init[i]

        def objective(vars):
            # maximize sum of radii -> minimize negative sum of radii
            return -np.sum([vars[3*i+2] for i in range(n)])

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                c_opt, r_opt = _extract_arrays(res.x, n)
                c_opt, r_opt = _repair_and_validate(c_opt, r_opt, n)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt, r_opt)
        except Exception:
            pass

    if best_packing is None:
        # Fallback to layout 1 repaired
        c, r = _repair_and_validate(layouts[0][0], layouts[0][1], n)
        best_packing = (c, r)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
