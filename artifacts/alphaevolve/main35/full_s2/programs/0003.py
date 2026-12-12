"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_initial_layouts(n):
        layouts = []

        # Layout 1: Grid-based with varied sizes
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.5 / (k + 0.5)
        centers1 = []
        radii1 = []
        for i in range(k):
            for j in range(k):
                if len(centers1) < n:
                    x = (2 * i + 1) * 0.5 / k
                    y = (2 * j + 1) * 0.5 / k
                    centers1.append([x, y])
                    # Corner/edge bias
                    dist_to_center = max(abs(x - 0.5), abs(y - 0.5))
                    radii1.append(r_base * (1.0 + 0.3 * dist_to_center))
        layouts.append((np.array(centers1), np.array(radii1)))

        # Layout 2: Hexagonal-ish packing
        centers2 = []
        radii2 = []
        rows = int(np.ceil(np.sqrt(n * 1.2)))
        idx = 0
        for r_row in range(rows):
            cols = rows if r_row % 2 == 0 else rows - 1
            for c_col in range(cols):
                if idx >= n:
                    break
                y = (r_row + 0.5) / rows
                x = (c_col + (0.5 if r_row % 2 != 0 else 0.0)) / (rows - 0.5 if r_row % 2 != 0 else rows)
                x = np.clip(x, 0.1, 0.9)
                y = np.clip(y, 0.1, 0.9)
                centers2.append([x, y])
                radii2.append(0.3 / rows)
                idx += 1
        if len(centers2) == n:
            layouts.append((np.array(centers2), np.array(radii2)))

        # Layout 3: Corner/edge heavy mix
        centers3 = []
        radii3 = []
        # Place large ones at corners
        corners = [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.5, 0.5]]
        for c in corners[:min(n, len(corners))]:
            centers3.append(c)
            radii3.append(0.18)
        # Fill rest
        while len(centers3) < n:
            x = np.random.uniform(0.15, 0.85)
            y = np.random.uniform(0.15, 0.85)
            centers3.append([x, y])
            radii3.append(0.08)
        layouts.append((np.array(centers3), np.array(radii3)))

        return layouts

    def objective(x):
        return -np.sum(x[2*n:])

    def make_constraints(n):
        cons = []
        # Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})       # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[i] - x[2*n + i]}) # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})     # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[n + i] - x[2*n + i]}) # 1 - y_i - r_i >= 0

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: (x[i] - x[j])**2 + (x[n + i] - x[n + j])**2 - (x[2*n + i] + x[2*n + j])**2
                })
        return cons

    constraints = make_constraints(n)
    layouts = get_initial_layouts(n)

    best_centers = None
    best_radii = None
    best_score = -1.0

    # Ensure we have a valid fallback
    fallback_centers, fallback_radii = layouts[0]
    # Shrink fallback to be safe
    fallback_radii *= 0.8
    best_centers = fallback_centers
    best_radii = fallback_radii
    best_score = np.sum(best_radii)

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        x0 = np.concatenate([centers_init[:, 0], centers_init[:, 1], radii_init])
        
        # Clip initial radii to be positive and fit inside
        for i in range(n):
            x0[2*n + i] = max(0.01, min(x0[2*n + i], 0.25))

        try:
            res = minimize(objective, x0, method='SLSQP', constraints=constraints,
                           options={'maxiter': 150, 'ftol': 1e-6})
            
            if res.success or res.fun < -best_score:
                cand_x = res.x[:n]
                cand_y = res.x[n:2*n]
                cand_r = res.x[2*n:]
                
                # Validate and strictly enforce bounds
                valid = True
                for i in range(n):
                    if cand_r[i] <= 0 or cand_x[i] < cand_r[i] or cand_x[i] > 1 - cand_r[i] or \
                       cand_y[i] < cand_r[i] or cand_y[i] > 1 - cand_r[i]:
                        valid = False
                        break
                    for j in range(i + 1, n):
                        dist = np.hypot(cand_x[i] - cand_x[j], cand_y[i] - cand_y[j])
                        if dist < cand_r[i] + cand_r[j] - 1e-8:
                            # slight correction / shrink if needed
                            cand_r[i] *= 0.98
                            cand_r[j] *= 0.98

                if valid:
                    score = np.sum(cand_r)
                    if score > best_score:
                        best_score = score
                        best_centers = np.column_stack([cand_x, cand_y])
                        best_radii = cand_r
        except Exception:
            continue

    # Final safety check and shrink to guarantee validity under 1e-9 tolerance
    for i in range(n):
        best_radii[i] = min(best_radii[i], best_centers[i, 0], 1.0 - best_centers[i, 0],
                            best_centers[i, 1], 1.0 - best_centers[i, 1])
    
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.hypot(best_centers[i, 0] - best_centers[j, 0], best_centers[i, 1] - best_centers[j, 1])
            if dist < best_radii[i] + best_radii[j]:
                factor = dist / (best_radii[i] + best_radii[j])
                best_radii[i] *= factor * 0.9999
                best_radii[j] *= factor * 0.9999

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
