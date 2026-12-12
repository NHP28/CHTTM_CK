"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_time_left():
        return time_budget - (time.perf_counter() - start_time)

    def generate_initial_layouts(n):
        layouts = []
        
        # 1. Hexagonal-like / perturbed grid
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.15, 0.85, k)
        ys = np.linspace(0.15, 0.85, k)
        xx, yy = np.meshgrid(xs, ys)
        pts = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        # Vary radii: larger in center, smaller outside or vice-versa
        dists_center = np.linalg.norm(pts - 0.5, axis=1)
        radii = np.clip(0.12 - 0.08 * dists_center, 0.03, 0.15)[:n]
        if len(radii) < n:
            radii = np.pad(radii, (0, n - len(radii)), constant_values=0.04)
        layouts.append((pts, radii))
        
        # 2. Corner-heavy layout
        pts_list = [
            [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9],
            [0.3, 0.1], [0.7, 0.1], [0.1, 0.3], [0.1, 0.7],
            [0.9, 0.3], [0.9, 0.7], [0.3, 0.9], [0.7, 0.9],
            [0.5, 0.1], [0.1, 0.5], [0.9, 0.5], [0.5, 0.9],
            [0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7],
            [0.5, 0.3], [0.3, 0.5], [0.7, 0.5], [0.5, 0.7],
            [0.5, 0.5], [0.5, 0.5]
        ]
        pts = np.array(pts_list[:n], dtype=float)
        # Add slight jitter
        pts += np.random.uniform(-0.01, 0.01, pts.shape)
        pts = np.clip(pts, 0.05, 0.95)
        radii = np.full(n, 0.05)
        # Make corner/edge ones larger
        for i in range(n):
            x, y = pts[i]
            r = min(x, 1-x, y, 1-y) * 0.95
            radii[i] = max(0.03, min(0.12, r))
        layouts.append((pts, radii))

        # 3. Random valid-ish start
        np.random.seed(42)
        pts = np.random.uniform(0.1, 0.9, (n, 2))
        radii = np.full(n, 0.04)
        layouts.append((pts, radii))
        
        return layouts

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.ravel(), radii])

    def vector_to_pack(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    def make_valid(centers, radii):
        # Enforce boundary constraints
        radii = np.maximum(radii, 1e-4)
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
        
        # Enforce pair-wise non-overlap by scaling down radii if needed or moving
        for _ in range(5):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d > 1e-8:
                            overlap = min_d - d
                            # push apart
                            dir_vec = (centers[j] - centers[i]) / d
                            centers[i] -= dir_vec * (overlap * 0.5)
                            centers[j] += dir_vec * (overlap * 0.5)
                        else:
                            centers[i] += np.random.uniform(-0.01, 0.01, 2)
                        changed = True
            # Re-enforce boundary
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not changed:
                break
        return centers, radii

    def objective(x):
        return -np.sum(x[2*n:])

    def objective_jac(x):
        jac = np.zeros_like(x)
        jac[2*n:] = -1.0
        return jac

    def get_constraints():
        cons = []
        # Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            def c_xmin(x, idx=i): return x[idx*2] - x[2*n + idx]
            def c_xmax(x, idx=i): return 1.0 - x[idx*2] - x[2*n + idx]
            def c_ymin(x, idx=i): return x[idx*2+1] - x[2*n + idx]
            def c_ymax(x, idx=i): return 1.0 - x[idx*2+1] - x[2*n + idx]
            
            def j_xmin(x, idx=i):
                j = np.zeros_like(x)
                j[idx*2] = 1.0
                j[2*n + idx] = -1.0
                return j
            def j_xmax(x, idx=i):
                j = np.zeros_like(x)
                j[idx*2] = -1.0
                j[2*n + idx] = -1.0
                return j
            def j_ymin(x, idx=i):
                j = np.zeros_like(x)
                j[idx*2+1] = 1.0
                j[2*n + idx] = -1.0
                return j
            def j_ymax(x, idx=i):
                j = np.zeros_like(x)
                j[idx*2+1] = -1.0
                j[2*n + idx] = -1.0
                return j

            cons.append({'type': 'ineq', 'fun': c_xmin, 'jac': j_xmin})
            cons.append({'type': 'ineq', 'fun': c_xmax, 'jac': j_xmax})
            cons.append({'type': 'ineq', 'fun': c_ymin, 'jac': j_ymin})
            cons.append({'type': 'ineq', 'fun': c_ymax, 'jac': j_ymax})

        # Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def c_dist(x, idx1=i, idx2=j):
                    dx = x[idx1*2] - x[idx2*2]
                    dy = x[idx1*2+1] - x[idx2*2+1]
                    return np.sqrt(dx*dx + dy*dy) - (x[2*n + idx1] + x[2*n + idx2])
                
                def j_dist(x, idx1=i, idx2=j):
                    j = np.zeros_like(x)
                    dx = x[idx1*2] - x[idx2*2]
                    dy = x[idx1*2+1] - x[idx2*2+1]
                    d = np.sqrt(dx*dx + dy*dy)
                    if d < 1e-12:
                        d = 1e-12
                    # derivatives w.r.t x1, y1, x2, y2, r1, r2
                    factor = 1.0 / d
                    j[idx1*2] = dx * factor
                    j[idx1*2+1] = dy * factor
                    j[idx2*2] = -dx * factor
                    j[idx2*2+1] = -dy * factor
                    j[2*n + idx1] = -1.0
                    j[2*n + idx2] = -1.0
                    return j

                cons.append({'type': 'ineq', 'fun': c_dist, 'jac': j_dist})
        return cons

    layouts = generate_initial_layouts(n)
    constraints = get_constraints()

    best_score = -1.0
    best_packing = None

    # Bounds for variables: centers in [0, 1], radii in [1e-4, 0.5]
    bounds = []
    for _ in range(n):
        bounds.append((0.0, 1.0)) # x
        bounds.append((0.0, 1.0)) # y
    for _ in range(n):
        bounds.append((1e-4, 0.5)) # r

    attempt = 0
    while get_time_left() > 0.5:
        if attempt < len(layouts):
            centers, radii = layouts[attempt]
        else:
            # Perturbed random restart
            base_c, base_r = best_packing if best_packing is not None else layouts[0]
            centers = base_c + np.random.normal(0, 0.02, base_c.shape)
            radii = base_r * np.random.uniform(0.9, 1.1, base_r.shape)
        
        centers, radii = make_valid(centers, radii)
        x0 = pack_to_vector(centers, radii)

        time_allowance = min(2.0, max(0.2, get_time_left() - 0.3))
        if time_allowance <= 0.1:
            break

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                jac=objective_jac,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < -0.1:
                c_opt, r_opt = vector_to_pack(res.x)
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            pass

        attempt += 1

    if best_packing is None:
        c, r = layouts[0]
        best_packing = make_valid(c, r)

    # Final polish: strict safety shrink to guarantee valid tolerance 1e-9
    centers, radii = best_packing
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0] - 1e-8, 1.0 - centers[i, 0] - 1e-8,
                       centers[i, 1] - 1e-8, 1.0 - centers[i, 1] - 1e-8)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            min_r = radii[i] + radii[j]
            if d < min_r + 1e-8:
                scale = (d - 1e-8) / min_r if min_r > 0 else 1.0
                if scale < 1.0:
                    radii[i] *= max(0.0, scale)
                    radii[j] *= max(0.0, scale)

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
