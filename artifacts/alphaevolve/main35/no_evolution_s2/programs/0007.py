"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_initial_layouts(n):
        layouts = []
        
        # 1. Grid layout
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.95)
        layouts.append((centers, radii))
        
        # 2. Hexagonal / staggered layout with varied radii (larger at corners/edges)
        centers = []
        radii = []
        # Place some large circles in corners and center
        # We can generate a mix of positions
        np.random.seed(42)
        # Let's create a diverse mix using random perturbations or structured templates
        xs = np.linspace(0.1, 0.9, int(np.sqrt(n)))
        ys = np.linspace(0.1, 0.9, int(np.sqrt(n)))
        xx, yy = np.meshgrid(xs, ys)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        if len(pts) >= n:
            pts = pts[:n]
        else:
            extra = np.random.uniform(0.1, 0.9, (n - len(pts), 2))
            pts = np.vstack([pts, extra])
        
        c = pts.copy()
        rad = np.ones(n) * 0.08
        layouts.append((c, rad))
        
        # 3. Random valid-ish start
        for seed in [1, 2, 3]:
            np.random.seed(seed)
            c = np.random.uniform(0.15, 0.85, (n, 2))
            rad = np.random.uniform(0.04, 0.08, n)
            layouts.append((c, rad))
            
        return layouts

    def objective(x_vars):
        # maximize sum of radii -> minimize negative sum of radii
        return -np.sum(x_vars[2*n:])

    def constraints_func(x_vars):
        c = x_vars[:2*n].reshape((n, 2))
        r = x_vars[2*n:]
        
        cons = []
        # Containment constraints: r_i <= c_i[0] <= 1 - r_i, r_i <= c_i[1] <= 1 - r_i
        for i in range(n):
            cons.append(c[i, 0] - r[i])
            cons.append(1.0 - r[i] - c[i, 0])
            cons.append(c[i, 1] - r[i])
            cons.append(1.0 - r[i] - c[i, 1])
            cons.append(r[i] - 0.01) # min radius

        # Distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                cons.append(dist - (r[i] + r[j]))
                
        return np.array(cons)

    def jacobian(x_vars):
        c = x_vars[:2*n].reshape((n, 2))
        r = x_vars[2*n:]
        
        # Number of constraints
        # 4*n containment + n*l(n-1)/2 distance
        num_dist = n * (n - 1) // 2
        num_cons = 4 * n + num_dist + n # +n for min radius
        
        jac = np.zeros((num_cons, 3 * n))
        
        row = 0
        for i in range(n):
            # c[i, 0] - r[i] >= 0
            jac[row, 2*i] = 1.0
            jac[row, 2*n + i] = -1.0
            row += 1
            # 1 - r - c[i,0] >= 0
            jac[row, 2*i] = -1.0
            jac[row, 2*n + i] = -1.0
            row += 1
            # c[i, 1] - r[i] >= 0
            jac[row, 2*i + 1] = 1.0
            jac[row, 2*n + i] = -1.0
            row += 1
            # 1 - r - c[i,1] >= 0
            jac[row, 2*i + 1] = -1.0
            jac[row, 2*n + i] = -1.0
            row += 1

        for i in range(n):
            # r[i] - 0.01 >= 0
            jac[row, 2*n + i] = 1.0
            row += 1

        for i in range(n):
            for j in range(i + 1, n):
                diff = c[i] - c[j]
                dist = np.linalg.norm(diff)
                if dist > 1e-12:
                    unit = diff / dist
                else:
                    unit = np.array([1.0, 0.0])
                
                # dist - (r_i + r_j) >= 0
                # wrt c[i]: unit
                # wrt c[j]: -unit
                # wrt r_i: -1
                # wrt r_j: -1
                jac[row, 2*i : 2*i+2] = unit
                jac[row, 2*j : 2*j+2] = -unit
                jac[row, 2*n + i] = -1.0
                jac[row, 2*n + j] = -1.0
                row += 1
                
        return jac

    best_score = -1.0
    best_packing = None

    layouts = get_initial_layouts(n)
    
    # Try optimizing each layout if time permits
    for idx, (c_init, r_init) in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.75:
            break
            
        x0 = np.concatenate([c_init.ravel(), r_init])
        
        # Bounds: centers in [0, 1], radii in [0.01, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.01, 0.5)] * n
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=lambda x: np.concatenate([np.zeros(2*n), -np.ones(n)]),
                constraints={'type': 'ineq', 'fun': constraints_func, 'jac': jacobian},
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                
                # Make strictly feasible and validate
                # Shrink slightly to avoid numerical issues
                r_opt *= 0.999
                
                # Check validity
                valid = True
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
                    score = np.sum(r_opt)
                    if score > best_score:
                        best_score = score
                        best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_packing is not None:
        centers, radii = best_packing
    else:
        # Fallback to safe grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)

    # Final enforcement of strict validity
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
    
    # Distance fix
    for _ in range(5):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                s = radii[i] + radii[j]
                if d < s:
                    over = (s - d) / 2.0 + 1e-8
                    radii[i] = max(0.01, radii[i] - over)
                    radii[j] = max(0.01, radii[j] - over)
                    changed =if not changed: pass

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
