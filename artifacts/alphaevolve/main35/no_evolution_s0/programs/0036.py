"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_initial_layouts(n):
        layouts = []
        
        # Layout 1: Square grid
        k = int(np.ceil(np.sqrt(n)))
        r0 = 0.45 / k
        c1 = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        r1 = np.full(n, r0)
        layouts.append((c1, r1))
        
        # Layout 2: Hexagonal-ish perturbation
        c2 = c1.copy()
        for i in range(n):
            c2[i, 0] += np.random.uniform(-0.02, 0.02)
            c2[i, 1] += np.random.uniform(-0.02, 0.02)
        layouts.append((c2, r1.copy()))
        
        # Layout 3: Corner/edge biased sizes + random centers
        c3 = np.random.uniform(0.1, 0.9, size=(n, 2))
        r3 = np.random.uniform(0.03, 0.12, size=n)
        layouts.append((c3, r3))
        
        # Layout 4: Rings / layered
        c4 = []
        # Center circle
        c4.append([0.5, 0.5])
        # Inner ring
        for i in range(6):
            angle = i * 2 * np.pi / 6
            c4.append([0.5 + 0.22 * np.cos(angle), 0.5 + 0.22 * np.sin(angle)])
        # Outer ring / corners
        for i in range(n - len(c4)):
            angle = i * 2 * np.pi / max(1, (n - len(c4)))
            c4.append([0.5 + 0.38 * np.cos(angle), 0.5 + 0.38 * np.sin(angle)])
        c4 = np.array(c4[:n])
        r4 = np.full(n, 0.06)
        layouts.append((c4, r4))

        return layouts

    def pack_to_vars(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vars_to_pack(x, n):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    def make_constraints(n):
        cons = []
        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def overlap_constraint(x, i=i, j=j):
                    centers, radii = vars_to_pack(x, n)
                    dx = centers[i, 0] - centers[j, 0]
                    dy = centers[i, 1] - centers[j, 1]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    return dist - (radii[i] + radii[j])
                cons.append({'type': 'ineq', 'fun': overlap_constraint})
        return cons

    def make_bounds(n):
        bounds = []
        # x_i, y_i between 0 and 1
        for i in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        # r_i between 0.01 and 0.5
        for i in range(n):
            bounds.append((0.01, 0.5))
        return bounds

    def make_box_constraints(n):
        cons = []
        for i in range(n):
            def box_xmin(x, i=i):
                centers, radii = vars_to_pack(x, n)
                return centers[i, 0] - radii[i]
            def box_xmax(x, i=i):
                centers, radii = vars_to_pack(x, n)
                return 1.0 - radii[i] - centers[i, 0]
            def box_ymin(x, i=i):
                centers, radii = vars_to_pack(x, n)
                return centers[i, 1] - radii[i]
            def box_ymax(x, i=i):
                centers, radii = vars_to_pack(x, n)
                return 1.0 - radii[i] - centers[i, 1]
            cons.append({'type': 'ineq', 'fun': box_xmin})
            cons.append({'type': 'ineq', 'fun': box_xmax})
            cons.append({'type': 'ineq', 'fun': box_ymin})
            cons.append({'type': 'ineq', 'fun': box_ymax})
        return cons

    def objective(x):
        centers, radii = vars_to_pack(x, n)
        return -np.sum(radii) # maximize sum of radii -> minimize negative sum

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts(n)
    constraints = make_constraints(n) + make_box_constraints(n)
    bounds = make_bounds(n)

    for centers_init, radii_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
        
        # Ensure initial is valid by shrinking radii if needed
        radii_init = radii_init.copy()
        # Simple initial push apart / shrink
        x0 = pack_to_vars(centers_init, radii_init)
        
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
                centers, radii = vars_to_pack(res.x, n)
                score = np.sum(radii)
                if score > best_score:
                    # Verify validity strictly
                    valid = True
                    # Check box
                    for i in range(n):
                        if radii[i] <= 0 or centers[i, 0] - radii[i] < -1e-9 or centers[i, 0] + radii[i] > 1.0 + 1e-9 or \
                           centers[i, 1] - radii[i] < -1e-9 or centers[i, 1] + radii[i] > 1.0 + 1e-9:
                            valid = False
                    # Check overlaps
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.linalg.norm(centers[i] - centers[j])
                            if d < radii[i] + radii[j] - 1e-9:
                                valid = False
                    if valid and score > best_score:
                        best_score = score
                        best_centers = centers
                        best_radii = radii
        except Exception:
            continue

    # Fallback if no valid layout found from optimizer
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final post-processing: strictly enforce all constraints by scaling down slightly if needed
    for _ in range(5):
        valid = True
        for i in range(n):
            best_radii[i] = max(1e-5, best_radii[i])
            best_centers[i, 0] = np.clip(best_centers[i, 0], best_radii[i], 1.0 - best_radii[i])
            best_centers[i, 1] = np.clip(best_centers[i, 1], best_radii[i], 1.0 - best_radii[i])
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(best_centers[i] - best_centers[j])
                s = best_radii[i] + best_radii[j]
                if d < s:
                    valid = False
                    over = s - d
                    best_radii[i] -= over * 0.55
                    best_radii[j] -= over * 0.55
        if valid:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
