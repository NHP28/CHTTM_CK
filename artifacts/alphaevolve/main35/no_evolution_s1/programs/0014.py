"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def check_valid(centers, radii):
        if centers.shape != (n, 2) or radii.shape != (n,):
            return False
        if np.any(~np.isfinite(centers)) or np.any(~np.isfinite(radii)):
            return False
        if np.any(radii <= 0):
            return False
        # Boundaries
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlaps
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        req = radii[:, None] + radii[None, :]
        if np.any(dist < req - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink slightly to be safe
        for _ in range(5):
            changed = False
            for i in range(n):
                # Bounds
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-8:
                            # Push apart arbitrarily
                            centers[j] += 1e-4
                        else:
                            overlap = min_d - d
                            dir_vec = (centers[j] - centers[i]) / d
                            # move both apart
                            centers[i] -= dir_vec * (overlap * 0.5)
                            centers[j] += dir_vec * (overlap * 0.5)
                            changed = True
            # Shrink radii if needed
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            req = radii[:, None] + radii[None, :]
            violations = req - dist
            max_viol = np.max(violations)
            if max_viol > 0:
                radii -= max_viol * 0.51
                radii = np.maximum(radii, 1e-4)
            if not changed and max_viol <= 0:
                break
        # Final clip
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
        return centers, radii

    # Generate initial candidates
    candidates = []
    
    # Candidate 1: Grid with variable radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.4 / k
    centers_1 = []
    radii_1 = []
    for i in range(k):
        for j in range(k):
            if len(centers_1) < n:
                # Give corners/edges slightly different radii
                x = (i + 0.5) / k
                y = (j + 0.5) / k
                centers_1.append([x, y])
                # Larger near center or corners
                radii_1.append(r_base * (0.8 + 0.4 * np.random.rand()))
    candidates.append((np.array(centers_1), np.array(radii_1)))

    # Candidate 2: Hexagonal-ish layout
    centers_2 = []
    radii_2 = []
    row = 0
    y = 0.1
    while len(centers_2) < n and y <= 0.9:
        x_step = 0.15
        x = 0.1 + (row % 2) * (x_step / 2)
        while len(centers_2) < n and x <= 0.9:
            centers_2.append([x, y])
            radii_2.append(0.06 + 0.02 * np.random.randn())
            x += x_step
        y += 0.13
        row += 1
    # Pad if needed
    while len(centers_2) < n:
        centers_2.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        radii_2.append(0.05)
    candidates.append((np.array(centers_2[:n]), np.abs(np.array(radii_2[:n])) + 0.01))

    # Candidate 3: Random valid-ish
    for _ in range(3):
        c = np.random.uniform(0.15, 0.85, size=(n, 2))
        r = np.full(n, 0.05)
        candidates.append((c, r))

    best_centers, best_radii = None, None
    best_score = -1.0

    # Fallback default
    k_def = int(np.ceil(np.sqrt(n)))
    r_def = 0.5 / k_def
    fallback_centers = np.array([[(2 * i + 1) * r_def, (2 * j + 1) * r_def] for i in range(k_def) for j in range(k_def)][:n])
    fallback_radii = np.full(n, r_def)
    best_centers, best_radii = fallback_centers, fallback_radii
    best_score = np.sum(best_radii)

    # Optimization loop
    for centers_init, radii_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        centers_init, radii_init = make_valid(centers_init, radii_init)
        
        # x is flattened: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([centers_init[:, 0], centers_init[:, 1], radii_init])

        def objective(x):
            # Maximize sum of radii -> minimize negative sum
            return -np.sum(x[2*n:])

        def constraints_fun(x):
            cx = x[:n]
            cy = x[n:2*n]
            rad = x[2*n:]
            
            cons = []
            # Box constraints: cx - rad >= 0, 1 - cx - rad >= 0, cy - rad >= 0, 1 - cy - rad >= 0
            cons.extend(cx - rad)
            cons.extend(1.0 - cx - rad)
            cons.extend(cy - rad)
            cons.extend(1.0 - cy - rad)
            cons.extend(rad - 1e-4) # min radius
            
            # Distance constraints between pairs
            for i in range(n):
                for j in range(i + 1, n):
                    dx = cx[i] - cx[j]
                    dy = cy[i] - cy[j]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    cons.append(dist - (rad[i] + rad[j]))
                    
            return np.array(cons)

        # Use SLSQP with bounds or constraints
        # Setting bounds for variables
        bounds = [(0, 1)] * (2 * n) + [(1e-4, 0.5)] * n
        
        try:
            # We can use constraints dict for SLSQP
            # But distance constraints can be numerous (n*(n-1)/2 = 325 for n=26), perfectly fine for SLSQP.
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints={'type': 'ineq', 'fun': constraints_fun},
                options={'maxiter': 100, 'ftol': 1e-4}
            )
            
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if check_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            pass

    # If time permits, do local random restarts around the best
    while time.perf_counter() - start_time < time_budget * 0.9:
        noise_c = best_centers + np.random.normal(0, 0.01, size=best_centers.shape)
        noise_r = best_radii * np.random.uniform(0.95, 1.05, size=best_radii.shape)
        noise_c, noise_r = make_valid(noise_c, noise_r)
        
        x0 = np.concatenate([noise_c[:, 0], noise_c[:, 1], noise_r])
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=[(0, 1)] * (2 * n) + [(1e-4, 0.5)] * n,
                constraints={'type': 'ineq', 'fun': constraints_fun},
                options={'maxiter': 50, 'ftol': 1e-4}
            )
            if res.success or res.fun < 0:
                opt_x = res.x
                c_opt = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                r_opt = opt_x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                if check_valid(c_opt, r_opt):
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = c_opt
                        best_radii = r_opt
        except Exception:
            break

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
