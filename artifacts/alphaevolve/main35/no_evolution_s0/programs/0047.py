"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def make_valid(centers, radii, n):
    """Greedily adjust radii and push slightly to satisfy constraints strictly."""
    # Ensure all radii are positive and strictly inside
    radii = np.maximum(radii, 1e-4)
    for i in range(n):
        x, y = centers[i]
        r = radii[i]
        radii[i] = min(r, x, 1 - x, y, 1 - y)
    
    # Enforce non-overlap
    for _ in range(50):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                sum_r = radii[i] + radii[j]
                if dist < sum_r:
                    # scale down radii slightly
                    diff = sum_r - dist
                    radii[i] = max(1e-5, radii[i] - diff * 0.55)
                    radii[j] = max(1e-5, radii[j] - diff * 0.55)
                    changed = True
        # Also re-check boundaries
        for i in range(n):
            x, y = centers[i]
            radii[i] = min(radii[i], x, 1 - x, y, 1 - y)
        if not changed:
            break
    return centers, radii

def generate_initial_layouts(n):
    layouts = []
    
    # 1. Hexagonal-like / staggered rows
    rows = int(np.ceil(np.sqrt(n)))
    cols = int(np.ceil(n / rows))
    xs = np.linspace(0.1, 0.9, cols)
    ys = np.linspace(0.1, 0.9, rows)
    pts = []
    for r_idx, y in enumerate(ys):
        offset = 0.05 if (r_idx % 2 == 1) else 0.0
        for x in xs:
            nx = x + offset
            if 0.05 <= nx <= 0.95:
                pts.append([nx, y])
    pts = np.array(pts)
    if len(pts) >= n:
        pts = pts[:n]
    else:
        # pad randomly
        extra = n - len(pts)
        pts = np.vstack([pts, np.random.uniform(0.1, 0.9, (extra, 2))])
    
    # Estimate reasonable initial radii
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(np.linalg.norm(pts[i] - pts[j]))
    init_r = max(0.01, np.mean(dists) * 0.3)
    radii = np.full(n, init_r)
    layouts.append((pts, radii))
    
    # 2. Corner heavy + random center
    pts2 = np.array([
        [0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9],
        [0.5, 0.1], [0.5, 0.9], [0.1, 0.5], [0.9, 0.5],
        [0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7],
        [0.5, 0.5]
    ])
    if n > len(pts2):
        extra = n - len(pts2)
        pts2 = np.vstack([pts2, np.random.uniform(0.2, 0.8, (extra, 2))])
    else:
        pts2 = pts2[:n]
    layouts.append((pts2, np.full(n, 0.08)))
    
    # 3. Pure random uniform
    for _ in range(3):
        pts3 = np.random.uniform(0.15, 0.85, (n, 2))
        layouts.append((pts3, np.full(n, 0.05)))
        
    return layouts

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_score = -1.0
    best_centers = None
    best_radii = None
    
    layouts = generate_initial_layouts(n)
    
    # Add perturbed versions
    extra_layouts = []
    for pts, rads in layouts:
        for _ in range(2):
            p_pts = np.clip(pts + np.random.normal(0, 0.02, pts.shape), 0.05, 0.95)
            extra_layouts.append((p_pts, rads.copy()))
    layouts.extend(extra_layouts)
    
    for pts, rads in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        # Optimization variables: [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([pts.flatten(), rads])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def jac_objective(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # Equivalent to: x_i - r_i >= 0, 1 - x_i - r_i >= 0, y_i - r_i >= 0, 1 - y_i - r_i >= 0
        for i in range(n):
            def c_xmin(x, i=i): return x[2*i] - x[2*n+i]
            def c_xmax(x, i=i): return 1.0 - x[2*i] - x[2*n+i]
            def c_ymin(x, i=i): return x[2*i+1] - x[2*n+i]
            def c_ymax(x, i=i): return 1.0 - x[2*i+1] - x[2*n+i]
            
            constraints.append({'type': 'ineq', 'fun': c_xmin})
            constraints.append({'type': 'ineq', 'fun': c_xmax})
            constraints.append({'type': 'ineq', 'fun': c_ymin})
            constraints.append({'type': 'ineq', 'fun': c_ymax})
            
        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        # Equivalent to: (x_i - x_j)^2 + (y_i - y_j)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def c_overlap(x, i=i, j=j):
                    dx = x[2*i] - x[2*j]
                    dy = x[2*i+1] - x[2*j+1]
                    ri = x[2*n+i]
                    rj = x[2*n+j]
                    return dx*dx + dy*dy - (ri + rj)**2
                constraints.append({'type': 'ineq', 'fun': c_overlap})
                
        # Bounds: coordinates in [0, 1], radii in [1e-5, 0.5]
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r
            
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=jac_objective,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt, n)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            pass

    if best_centers is None:
        # Fallback to simple valid grid if optimization failed completely
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii, n)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
