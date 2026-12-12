"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse initial layouts
    layouts = []
    
    # Layout 1: Grid-like with varying sizes (larger near corners/edges)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / (k + 0.5)
    centers1 = []
    radii1 = []
    for i in range(k):
        for j in range(k):
            if len(centers1) >= n:
                break
            x = (i + 0.5) / k
            y = (j + 0.5) / k
            # Make corners and edges slightly larger/smaller
            dist_center = max(abs(x - 0.5), abs(y - 0.5))
            r = r_base * (0.8 + 0.4 * dist_center)
            centers1.append([x, y])
            radii1.append(r)
    layouts.append((np.array(centers1[:n]), np.array(radii1[:n])))

    # Layout 2: Hexagonal-ish packing
    centers2 = []
    radii2 = []
    row = 0
    y = 0.1
    while len(centers2) < n and y <= 0.9:
        x_offset = 0.05 if row % 2 == 0 else 0.15
        x = x_offset
        while len(centers2) < n and x <= 0.95:
            centers2.append([x, y])
            radii2.append(0.08 + 0.02 * np.random.rand())
            x += 0.18
        y += 0.16
        row += 1
    # Pad if needed
    while len(centers2) < n:
        centers2.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        radii2.append(0.05)
    layouts.append((np.array(centers2[:n]), np.array(radii2[:n])))

    # Layout 3: Random valid small circles
    np.random.seed(42)
    centers3 = np.random.uniform(0.15, 0.85, size=(n, 2))
    radii3 = np.full(n, 0.06)
    layouts.append((centers3, radii3))

    best_packing = None
    best_score = -1.0

    def pack_to_vars(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vars_to_pack(x):
        return x[:2*n].reshape((n, 2)), x[2*n:]

    for centers_init, radii_init0 in layouts:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        x0 = pack_to_vars(centers_init, radii_init0)

        # Objective: maximize sum of radii -> minimize negative sum of radii
        def objective(x):
            _, radii = vars_to_pack(x)
            return -np.sum(radii)

        def jac_objective(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        def constraints_fun(x):
            centers, radii = vars_to_pack(x)
            cons = []
            
            # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i, r_i >= 0.01
            for i in range(n):
                xi, yi = centers[i]
                ri = radii[i]
                cons.append(xi - ri)
                cons.append(1.0 - ri - xi)
                cons.append(yi - ri)
                cons.append(1.0 - ri - yi)
                cons.append(ri - 0.01)

            # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
            for i in range(n):
                for j in range(i + 1, n):
                    dx = centers[i, 0] - centers[j, 0]
                    dy = centers[i, 1] - centers[j, 1]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    cons.append(dist - (radii[i] + radii[j]))

            return np.array(cons)

        # Setup bounds for variables
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((0.005, 0.5)) # r

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=jac_objective,
                constraints={'type': 'ineq', 'fun': constraints_fun},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-5}
            )
            
            if res.success or res.fun < 0:
                c_opt, r_opt = vars_to_pack(res.x)
                score = -res.fun
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt, r_opt)
        except Exception:
            continue

    if best_packing is None:
        best_packing = layouts[0]

    # Final safety correction to guarantee strict validity with tolerance 1e-9
    centers, radii = best_packing
    radii = radii * 0.995 # slight shrink to ensure strict inequality
    
    # Clip and ensure strict validity
    for i in range(n):
        radii[i] = max(0.01, radii[i])
        centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
        centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])

    # Further adjustment for overlapping pairs
    for _ in range(5):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i, 0] - centers[j, 0]
                dy = centers[i, 1] - centers[j, 1]
                dist = np.sqrt(dx*dx + dy*dy)
                min_dist = radii[i] + radii[j] + 1e-7
                if dist < min_dist:
                    diff = (min_dist - dist) / 2.0
                    if dist > 1e-8:
                        nx, ny = dx / dist, dy / dist
                    else:
                        nx, ny = 1.0, 0.0
                    centers[i, 0] += nx * diff
                    centers[i, 1] += ny * diff
                    centers[j, 0] -= nx * diff
                    centers[j, 1] -= ny * diff
                    radii[i] *= 0.99
                    radii[j] *= 0.99
                    changed = True
        # Clamp to bounds
        for i in range(n):
            centers[i, 0] = np.clip(centers[i, 0], radii[i] + 1e-8, 1.0 - radii[i] - 1e-8)
            centers[i, 1] = np.clip(centers[i, 1], radii[i] + 1e-8, 1.0 - radii[i] - 1e-8)
        if not changed:
            break

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
