"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def time_left():
        return time_budget - (time.perf_counter() - start_time)

    # Helper to generate candidate initial positions and radii
    def generate_candidates():
        cands = []
        
        # Candidate 1: Hexagonal-ish / staggered grid
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        xs = np.linspace(0.1, 0.9, cols)
        ys = np.linspace(0.1, 0.9, rows)
        pts = []
        for y in ys:
            for x in xs:
                pts.append([x, y])
        pts = np.array(pts[:n])
        rs = np.full(n, 0.5 / max(rows, cols))
        # Vary radii to mix sizes (larger corners/edges, smaller center)
        for i in range(n):
            dist_center = np.linalg.norm(pts[i] - np.array([0.5, 0.5]))
            rs[i] = np.clip(0.08 + 0.05 * dist_center, 0.04, 0.18)
        cands.append((pts, rs))

        # Candidate 2: Concentric rings + center
        pts = [[0.5, 0.5]]
        rs = [0.12]
        # Inner ring
        r1 = 0.22
        for i in range(6):
            angle = i * 2 * np.pi / 6
            pts.append([0.5 + r1 * np.cos(angle), 0.5 + r1 * np.sin(angle)])
            rs.append(0.09)
        # Outer ring / corners
        r2 = 0.38
        for i in range(12):
            angle = i * 2 * np.pi / 12 + 0.1
            pts.append([0.5 + r2 * np.cos(angle), 0.5 + r2 * np.sin(angle)])
            rs.append(0.08)
        # Remaining
        while len(pts) < n:
            pts.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            rs.append(0.06)
        pts = np.array(pts[:n])
        rs = np.array(rs[:n])
        cands.append((pts, rs))

        # Candidate 3: Random valid-ish start
        np.random.seed(42)
        pts = np.random.uniform(0.15, 0.85, (n, 2))
        rs = np.random.uniform(0.05, 0.12, n)
        cands.append((pts, rs))

        return cands

    def make_valid(centers, radii):
        # Ensure inside box
        radii = np.clip(radii, 1e-4, 0.49)
        for i in range(n):
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            
        # Shrink/adjust radii to resolve overlaps
        for _ in range(30):
            overlap = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        overlap = True
                        factor = d / min_d * 0.99
                        radii[i] *= np.sqrt(factor)
                        radii[j] *= np.sqrt(factor)
            if not overlap:
                break
        return centers, radii

    def optimize_layout(init_centers, init_radii, max_iter=80):
        # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([init_centers[:, 0], init_centers[:, 1], init_radii])

        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        def obj_grad(x):
            grad = np.zeros(3*n)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        
        # 1. Boundary constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        # x_i - r_i >= 0, 1 - r_i - x_i >= 0
        for i in range(n):
            def c_xmin(x, i=i): return x[i] - x[2*n + i]
            def c_xmax(x, i=i): return 1.0 - x[2*n + i] - x[i]
            def c_ymin(x, i=i): return x[n + i] - x[2*n + i]
            def c_ymax(x, i=i): return 1.0 - x[2*n + i] - x[n + i]
            cons.append({'type': 'ineq', 'fun': c_xmin})
            cons.append({'type': 'ineq', 'fun': c_xmax})
            cons.append({'type': 'ineq', 'fun': c_ymin})
            cons.append({'type': 'ineq', 'fun': c_ymax})

        # 2. Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def c_dist(x, i=i, j=j):
                    dx = x[i] - x[j]
                    dy = x[n + i] - x[n + j]
                    return np.sqrt(dx*dx + dy*dy + 1e-16) - (x[2*n + i] + x[2*n + j])
                cons.append({'type': 'ineq', 'fun': c_dist})

        # Bounds: radii positive, centers within [0, 1]
        bounds = [(0, 1)] * (2 * n) + [(1e-5, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', jac=obj_grad, constraints=cons,
                bounds=bounds, options={'maxiter': max_iter, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                opt_x = res.x
                centers = np.column_stack((opt_x[:n], opt_x[n:2*n]))
                radii = opt_x[2*n:]
                return make_valid(centers, radii)
        except Exception:
            pass
        
        return make_valid(init_centers.copy(), init_radii.copy())

    best_score = -1
    best_packing = None

    candidates = generate_candidates()
    for centers, radii in candidates:
        if time_left() < 0.2:
            break
        centers, radii = make_valid(centers, radii)
        # Quick local optimization
        max_iter = 50 if time_budget > 2.0 else 15
        centers, radii = optimize_layout(centers, radii, max_iter=max_iter)
        
        # Final strict validation pass
        centers, radii = make_valid(centers, radii)
        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_packing = (centers, radii)

    # If time permits, try random perturbations around best found
    while time_left() > 0.3 and best_packing is not None:
        pts = best_packing[0] + np.random.normal(0, 0.01, (n, 2))
        rs = best_packing[1] * np.random.uniform(0.95, 1.05, n)
        pts, rs = make_valid(pts, rs)
        pts, rs = optimize_layout(pts, rs, max_iter=25)
        pts, rs = make_valid(pts, rs)
        score = np.sum(rs)
        if score > best_score:
            best_score = score
            best_packing = (pts, rs)

    if best_packing is None:
        # Fallback
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * r + 0.05, (2 * j + 1) * r + 0.05] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = (centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
