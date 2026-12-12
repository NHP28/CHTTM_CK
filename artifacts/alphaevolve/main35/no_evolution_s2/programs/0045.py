"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_candidates(n):
        candidates = []
        
        # 1. Hexagonal-ish grid
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
        xs = np.linspace(0.1, 0.9, cols)
        ys = np.linspace(0.1, 0.9, rows)
        pts = []
        for r_idx, y in enumerate(ys):
            offset = 0.05 * (r_idx % 2)
            for x in xs:
                pts.append([np.clip(x + offset, 0.1, 0.9), y])
        pts = np.array(pts[:n])
        r_init = np.full(n, 0.04)
        x_init = np.column_stack([pts, r_init]).flatten()
        candidates.append(x_init)
        
        # 2. Corner/Edge biased + center
        np.random.seed(42)
        for _ in range(5):
            pts = np.random.uniform(0.15, 0.85, size=(n, 2))
            # Force some near corners/edges
            for i in range(min(4, n)):
                pts[i] = [np.random.choice([0.1, 0.9]), np.random.uniform(0.1, 0.9)]
            r_init = np.full(n, 0.03)
            candidates.append(np.column_stack([pts, r_init]).flatten())
            
        return candidates

    def run_optimization(x0, time_limit):
        # x is [x_0, y_0, r_0, ..., x_{n-1}, y_{n-1}, r_{n-1}]
        # Objective: minimize -sum(r_i)
        def objective(x):
            return -np.sum(x[2::3])
        
        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2::3] = -1.0
            return grad

        # Constraints
        # 1. Box constraints: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i, r_i >= 0.001
        # 2. Non-overlap: dist(i, j) >= r_i + r_j
        
        def constraints_func(x):
            cons = []
            # Box constraints
            for i in range(n):
                xi, yi, ri = x[3*i], x[3*i+1], x[3*i+2]
                cons.append(xi - ri)
                cons.append(1 - ri - xi)
                cons.append(yi - ri)
                cons.append(1 - ri - yi)
                cons.append(ri - 0.001)
            
            # Distance constraints
            for i in range(n):
                for j in range(i + 1, n):
                    dx = x[3*i] - x[3*j]
                    dy = x[3*i+1] - x[3*j+1]
                    dist = np.sqrt(dx*dx + dy*dy + 1e-12)
                    cons.append(dist - (x[3*i+2] + x[3*j+2]))
            return np.array(cons)

        # We use SLSQP with constraints
        # To respect time limit roughly, we set maxiter
        try:
            res = minimize(
                objective,
                x0,
                jac=obj_grad,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.nit > 0:
                return res.x
        except Exception:
            pass
        return x0

    best_score = -1.0
    best_centers = None
    best_radii = None

    candidates = get_candidates(n)
    
    # Add a fallback standard grid
    k = int(np.ceil(np.sqrt(n)))
    r_grid = 0.45 / k
    grid_pts = []
    for i in range(k):
        for j in range(k):
            if len(grid_pts) < n:
                grid_pts.append([ (i + 0.5) / k * 0.8 + 0.1, (j + 0.5) / k * 0.8 + 0.1 ])
    candidates.append(np.column_stack([np.array(grid_pts), np.full(n, r_grid)]).flatten())

    for idx, cand in enumerate(candidates):
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        # Add slight noise for diversity except for first
        if idx > 0:
            cand += np.random.normal(0, 0.02, size=cand.shape)
            # Ensure radii are positive
            cand[2::3] = np.clip(cand[2::3], 0.01, 0.2)
            # Ensure positions inside
            cand[0::3] = np.clip(cand[0::3], 0.05, 0.95)
            cand[1::3] = np.clip(cand[1::3], 0.05, 0.95)

        optimized = run_optimization(cand, time_budget)
        
        centers = optimized[0::3].reshape(n, 1)
        centers = np.hstack([centers, optimized[1::3].reshape(n, 1)])
        radii = optimized[2::3]
        
        # Post-process to ensure strict validity (tolerance 1e-9)
        # 1. Clip radii and positions strictly
        radii = np.maximum(radii, 1e-5)
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            
        # 2. Fix overlaps by shrinking slightly or iterative pushing
        for _ in range(5):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        overlap = min_d - d
                        # shrink both proportionally
                        s = radii[i] / (radii[i] + radii[j])
                        radii[i] = max(1e-5, radii[i] - overlap * s - 1e-7)
                        radii[j] = max(1e-5, radii[j] - overlap * (1 - s) - 1e-7)
                        changed = True
            if not changed:
                break
                
        # Final containment check
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])

        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_radii = radii.copy()

    if best_centers is None:
        # Fallback
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(i + 0.5) / k * 0.8 + 0.1, (j + 0.5) / k * 0.8 + 0.1] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.8)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
