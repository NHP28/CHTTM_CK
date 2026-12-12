"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def get_initial_layouts(n):
    layouts = []
    
    # Layout 1: Grid with varying sizes (larger near center or corners)
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    centers = []
    radii = []
    for i in range(k):
        for j in range(k):
            if len(centers) < n:
                x = (i + 0.5) / k
                y = (j + 0.5) / k
                # Distort towards corners/edges
                cx = x + 0.05 * np.sin(2 * np.pi * x)
                cy = y + 0.05 * np.sin(2 * np.pi * y)
                cx = np.clip(cx, r_base, 1 - r_base)
                cy = np.clip(cy, r_base, 1 - r_base)
                centers.append([cx, cy])
                # Larger near corners
                dist_corner = min(cx, 1-cx) + min(cy, 1-cy)
                radii.append(r_base * (1.2 - 0.4 * dist_corner))
    layouts.append((np.array(centers), np.array(radii)))

    # Layout 2: Hexagonal-ish packing
    centers = []
    radii = []
    rows = int(np.ceil(np.sqrt(n * 1.15)))
    r_hex = 0.45 / rows
    idx = 0
    for row in range(rows):
        if idx >= n: break
        y = r_hex + row * r_hex * np.sqrt(3)
        if y > 1 - r_hex: break
        cols = rows if row % 2 == 0 else rows - 1
        for col in range(cols):
            if idx >= n: break
            x = r_hex + col * 2 * r_hex + (r_hex if row % 2 != 0 else 0)
            if x > 1 - r_hex: continue
            centers.append([x, y])
            radii.append(r_hex * 0.95)
            idx += 1
    # Pad if needed
    while len(centers) < n:
        centers.append([0.5, 0.5])
        radii.append(r_hex * 0.5)
    layouts.append((np.array(centers[:n]), np.array(radii[:n])))

    # Layout 3: Concentric / spiral-like setup
    centers = []
    radii = []
    for i in range(n):
        angle = 2.4 * i
        rad = 0.4 * (1.0 - (i / max(1, n - 1)) * 0.7)
        x = 0.5 + rad * np.cos(angle)
        y = 0.5 + rad * np.sin(angle)
        r = 0.03 + 0.02 * (1.0 - i / n)
        x = np.clip(x, r, 1 - r)
        y = np.clip(y, r, 1 - r)
        centers.append([x, y])
        radii.append(r)
    layouts.append((np.array(centers), np.array(radii)))

    return layouts

def optimize_layout(centers_init, radii_init, time_limit):
    n = len(centers_init)
    x0 = np.zeros(3 * n)
    x0[0:n] = centers_init[:, 0]
    x0[n:2*n] = centers_init[:, 1]
    x0[2*n:3*n] = radii_init

    # Bounds
    bounds = []
    for i in range(n):
        bounds.append((0.01, 0.99)) # x
    for i in range(n):
        bounds.append((0.01, 0.99)) # y
    for i in range(n):
        bounds.append((0.005, 0.499)) # r

    # Objective: maximize sum of radii -> minimize negative sum
    def obj(x):
        return -np.sum(x[2*n:3*n])

    def obj_grad(x):
        grad = np.zeros(3 * n)
        grad[2*n:3*n] = -1.0
        return grad

    # Constraints
    # 1. Containment: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
    # 2. Non-overlap: dist >= r_i + r_j -> (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
    
    def constraints_func(x):
        cx = x[0:n]
        cy = x[n:2*n]
        r = x[2*n:3*n]
        
        cons = []
        # Containment
        for i in range(n):
            cons.append(cx[i] - r[i])
            cons.append(1.0 - cx[i] - r[i])
            cons.append(cy[i] - r[i])
            cons.append(1.0 - cy[i] - r[i])
            
        # Non-overlap
        for i in range(n):
            for j in range(i + 1, n):
                dx = cx[i] - cx[j]
                dy = cy[i] - cy[j]
                dist_sq = dx*dx + dy*dy
                min_dist = r[i] + r[j]
                cons.append(dist_sq - min_dist*min_dist)
        return np.array(cons)

    def constraints_jac(x):
        cx = x[0:n]
        cy = x[n:2*n]
        r = x[2*n:3*n]
        
        # Count constraints
        num_c = 4 * n + n * (n - 1) // 2
        jac = np.zeros((num_c, 3 * n))
        
        c_idx = 0
        for i in range(n):
            # cx[i] - r[i] >= 0
            jac[c_idx, i] = 1.0
            jac[c_idx, 2*n + i] = -1.0
            c_idx += 1
            # 1 - cx[i] - r[i] >= 0
            jac[c_idx, i] = -1.0
            jac[c_idx, 2*n + i] = -1.0
            c_idx += 1
            # cy[i] - r[i] >= 0
            jac[c_idx, n + i] = 1.0
            jac[c_idx, 2*n + i] = -1.0
            c_idx += 1
            # 1 - cy[i] - r[i] >= 0
            jac[c_idx, n + i] = -1.0
            jac[c_idx, 2*n + i] = -1.0
            c_idx += 1
            
        for i in range(n):
            for j in range(i + 1, n):
                dx = cx[i] - cx[j]
                dy = cy[i] - cy[j]
                ri = r[i]
                rj = r[j]
                
                # (cx_i - cx_j)^2 + (cy_i - cy_j)^2 - (r_i + r_j)^2 >= 0
                # derivative wrt cx_i: 2*dx
                jac[c_idx, i] = 2 * dx
                # derivative wrt cx_j: -2*dx
                jac[c_idx, j] = -2 * dx
                # derivative wrt cy_i: 2*dy
                jac[c_idx, n + i] = 2 * dy
                # derivative wrt cy_j: -2*dy
                jac[c_idx, n + n - n + n + j if False else n + j] = -2 * dy # n + j
                # derivative wrt r_i: -2*(r_i + r_j)
                jac[c_idx, 2*n + i] = -2 * (ri + rj)
                # derivative wrt r_j: -2*(r_i + r_j)
                jac[c_idx, 2*n + j] = -2 * (ri + rj)
                
                c_idx += 1
                
        return jac

    cons = {'type': 'ineq', 'fun': constraints_func, 'jac': constraints_jac}
    
    try:
        res = minimize(obj, x0, method='SLSQP', bounds=bounds, constraints=cons,
                       options={'maxiter': 150, 'ftol': 1e-6})
        if res.success or res.fun < obj(x0):
            opt_x = res.x
            return opt_x[0:n], opt_x[n:2*n], opt_x[2*n:3*n], -res.fun
    except Exception:
        pass
    return centers_init[:, 0], centers_init[:, 1], radii_init, np.sum(radii_init)

def make_valid(centers, radii):
    # Ensure strict validity by slightly shrinking radii and clamping centers
    n = len(radii)
    for i in range(n):
        centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
        centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
        
    for _ in range(5):
        changed = False
        for i in range(n):
            # Box constraints
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            if radii[i] < 1e-6:
                radii[i] = 1e-6
                
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.hypot(centers[i, 0] - centers[j, 0], centers[i, 1] - centers[j, 1])
                tot_r = radii[i] + radii[j]
                if dist < tot_r:
                    # Scale down both radii proportionally
                    factor = (dist / tot_r) * 0.9999999
                    radii[i] *= factor
                    radii[j] *= factor
                    changed = True
        if not changed:
            break
    return centers, radii

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    layouts = get_initial_layouts(n)
    
    best_score = -1.0
    best_centers = None
    best_radii = None
    
    # Try optimizing each layout
    for cx_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        try:
            cx, cy, r, score = optimize_layout(cx_init, r_init, time_budget)
            centers = np.stack([cx, cy], axis=-1)
            centers, r = make_valid(centers, r)
            current_score = np.sum(r)
            if current_score > best_score:
                best_score = current_score
                best_centers = centers
                best_radii = r
        except Exception:
            continue
            
    # Fallback if nothing succeeded
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    # Perturb and continue if time allows
    while time.perf_counter() - start_time < time_budget * 0.85:
        noise_c = np.random.normal(0, 0.01, best_centers.shape)
        noise_r = np.random.normal(0, 0.002, best_radii.shape)
        
        new_c = np.clip(best_centers + noise_c, 0.05, 0.95)
        new_r = np.clip(best_radii + noise_r, 0.01, 0.4)
        
        try:
            cx, cy, r, score = optimize_layout(new_c, new_r, time_budget)
            centers = np.stack([cx, cy], axis=-1)
            centers, r = make_valid(centers, r)
            current_score = np.sum(r)
            if current_score > best_score:
                best_score = current_score
                best_centers = centers
                best_radii = r
        except Exception:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
