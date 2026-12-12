"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-ish lattice with varied sizes
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        centers = []
        for x in xs:
            for y in ys:
                centers.append([x, y])
        centers = np.array(centers[:n])
        # perturb slightly
        centers += np.random.uniform(-0.01, 0.01, centers.shape)
        centers = np.clip(centers, 0.1, 0.9)
        radii = np.full(n, 0.05)
        layouts.append((centers.flatten(), radii))
        
        # Layout 2: Corner-heavy with central filler
        centers = []
        radii = []
        # Corners (large)
        corner_r = 0.15
        corners = [[corner_r, corner_r], [1-corner_r, corner_r], [corner_r, 1-corner_r], [1-corner_r, 1-corner_r]]
        for c in corners[:min(n, 4)]:
            centers.append(c)
            radii.append(corner_r)
        
        # Fill rest randomly/grid
        rem = n - len(centers)
        if rem > 0:
            rk = int(np.ceil(np.sqrt(rem)))
            rx = np.linspace(0.3, 0.7, rk)
            ry = np.linspace(0.3, 0.7, rk)
            for x in rx:
                for y in ry:
                    if len(centers) < n:
                        centers.append([x, y])
                        radii.append(0.04)
        centers = np.array(centers[:n])
        radii = np.array(radii[:n])
        layouts.append((centers.flatten(), radii))
        
        # Layout 3: Random valid-ish small circles
        centers = np.random.uniform(0.15, 0.85, (n, 2))
        radii = np.full(n, 0.04)
        layouts.append((centers.flatten(), radii))
        
        return layouts

    def objective(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        return -np.sum(x[2*n:])

    def objective_jac(x):
        jac = np.zeros_like(x)
        jac[2*n:] = -1.0
        return jac

    def get_constraints(n):
        constraints = []
        
        # Boundary constraints: r_i <= c_ix <= 1 - r_i and r_i <= c_iy <= 1 - r_i
        for i in range(n):
            # c_ix - r_i >= 0
            def make_b1(i):
                return lambda x: x[2*i] - x[2*n + i]
            def make_b1_jac(i):
                j = np.zeros(3*n)
                j[2*i] = 1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': make_b1(i), 'jac': make_b1_jac(i)})
            
            # 1 - r_i - c_ix >= 0
            def make_b2(i):
                return lambda x: 1.0 - x[2*n + i] - x[2*i]
            def make_b2_jac(i):
                j = np.zeros(3*n)
                j[2*i] = -1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': make_b2(i), 'jac': make_b2_jac(i)})
            
            # c_iy - r_i >= 0
            def make_b3(i):
                return lambda x: x[2*i+1] - x[2*n + i]
            def make_b3_jac(i):
                j = np.zeros(3*n)
                j[2*i+1] = 1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': make_b3(i), 'jac': make_b3_jac(i)})
            
            # 1 - r_i - c_iy >= 0
            def make_b4(i):
                return lambda x: 1.0 - x[2*n + i] - x[2*i+1]
            def make_b4_jac(i):
                j = np.zeros(3*n)
                j[2*i+1] = -1.0
                j[2*n + i] = -1.0
                return j
            constraints.append({'type': 'ineq', 'fun': make_b4(i), 'jac': make_b4_jac(i)})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_ov(i, j):
                    return lambda x: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n + i] + x[2*n + j])
                def make_ov_jac(i, j):
                    def jac_func(x):
                        dx = x[2*i] - x[2*j]
                        dy = x[2*i+1] - x[2*j+1]
                        dist = np.sqrt(dx*dx + dy*dy)
                        if dist < 1e-12:
                            dist = 1e-12
                        j = np.zeros(3*n)
                        j[2*i] = dx / dist
                        j[2*i+1] = dy / dist
                        j[2*j] = -dx / dist
                        j[2*j+1] = -dy / dist
                        j[2*n + i] = -1.0
                        j[2*n + j] = -1.0
                        return j
                    return jac_func
                constraints.append({'type': 'ineq', 'fun': make_ov(i, j), 'jac': make_ov_jac(i, j)})
                
        return constraints

    constraints = get_constraints(n)
    
    best_packing = None
    best_score = -1.0
    
    layouts = generate_initial_layouts(n)
    
    # Also add a simple grid layout as fallback
    k = int(np.ceil(np.sqrt(n)))
    r_grid = 0.4 / k
    centers_grid = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii_grid = np.full(n, r_grid * 0.9)
    layouts.append((centers_grid.flatten(), radii_grid))

    for centers_flat, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        x0 = np.concatenate([centers_flat, radii])
        
        # Bounds: centers in [0, 1], radii in [0.005, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.005, 0.5)] * n
        
        try:
            res = minimize(
                objective,
                x0,
                jac=objective_jac,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                score = -res.fun
                if score > best_score:
                    # Validate constraints strictly
                    c_opt = res.x[:2*n].reshape(n, 2)
                    r_opt = res.x[2*n:]
                    
                    # Check validity
                    valid = True
                    if np.any(r_opt <= 0) or not np.all(np.isfinite(res.x)):
                        valid = False
                    for i in range(n):
                        if c_opt[i, 0] - r_opt[i] < -1e-9 or c_opt[i, 0] + r_opt[i] > 1.0 + 1e-9:
                            valid = False
                        if c_opt[i, 1] - r_opt[i] < -1e-9 or c_opt[i, 1] + r_opt[i] > 1.0 + 1e-9:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(c_opt[i] - c_opt[j]) < r_opt[i] + r_opt[j] - 1e-9:
                                valid = False
                                
                    if valid:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        centers, radii = best_packing
    else:
        # Fallback to safe grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)

    # Final safety shrink to guarantee 100% validity under strict tolerances
    for _ in range(3):
        # Check boundaries and overlaps and slightly scale down if needed
        radii *= 0.999
        for i in range(n):
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
