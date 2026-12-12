"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-ish grid with varied sizes (larger near center/corners)
        centers1 = []
        radii1 = []
        rows = 5
        cols = 6
        for r_idx in range(rows):
            y = (r_idx + 0.5) / rows
            row_cols = cols if r_idx % 2 == 0 else cols - 1
            for c_idx in range(row_cols):
                if len(centers1) >= n:
                    break
                x = (c_idx + (0.5 if r_idx % 2 == 1 else 0.0)) / (cols - 0.5)
                x = np.clip(x, 0.05, 0.95)
                y_pos = np.clip(y, 0.05, 0.95)
                centers1.append([x, y_pos])
                # Larger in corners/center
                dist_center = np.sqrt((x - 0.5)**2 + (y_pos - 0.5)**2)
                rad = 0.08 + 0.04 * (0.5 - dist_center)
                radii1.append(max(0.03, rad))
        while len(centers1) < n:
            centers1.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii1.append(0.05)
        layouts.append((np.array(centers1), np.array(radii1)))
        
        # Layout 2: Rings / concentric + center
        centers2 = []
        radii2 = []
        centers2.append([0.5, 0.5])
        radii2.append(0.09)
        # Inner ring
        for i in range(8):
            angle = 2 * np.pi * i / 8
            r = 0.22
            centers2.append([0.5 + r * np.cos(angle), 0.5 + r * np.sin(angle)])
            radii2.append(0.07)
        # Outer ring / corners
        for i in range(12):
            angle = 2 * np.pi * i / 12 + 0.2
            r = 0.38
            centers2.append([0.5 + r * np.cos(angle), 0.5 + r * np.sin(angle)])
            radii2.append(0.06)
        # Remaining
        while len(centers2) < n:
            centers2.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii2.append(0.04)
        layouts.append((np.array(centers2[:n]), np.array(radii2[:n])))
        
        # Layout 3: Random valid-ish start
        np.random.seed(42)
        centers3 = np.random.uniform(0.15, 0.85, size=(n, 2))
        radii3 = np.random.uniform(0.04, 0.09, size=n)
        layouts.append((centers3, radii3))
        
        return layouts

    def pack_to_vars(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vars_to_pack(vars_vec, n):
        centers = vars_vec[:2*n].reshape((n, 2))
        radii = vars_vec[2*n:]
        return centers, radii

    def objective(vars_vec):
        # We want to maximize sum of radii -> minimize negative sum
        radii = vars_vec[2*n:]
        return -np.sum(radii)

    def objective_grad(vars_vec):
        grad = np.zeros_like(vars_vec)
        grad[2*n:] = -1.0
        return grad

    def make_constraints(n):
        cons = []
        # 1. Boundary constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({
                'type': 'ineq',
                'fun': lambda v, idx=i: v[2*idx] - v[2*n + idx],
                'jac': lambda v, idx=i: np.array([1.0 if k == 2*idx else (-1.0 if k == 2*n + idx else 0.0) for k in range(3*n)])
            })
            # 1 - x_i - r_i >= 0
            cons.append({
                'type': 'ineq',
                'fun': lambda v, idx=i: 1.0 - v[2*idx] - v[2*n + idx],
                'jac': lambda v, idx=i: np.array([-1.0 if k == 2*idx else (-1.0 if k == 2*n + idx else 0.0) for k in range(3*n)])
            })
            # y_i - r_i >= 0
            cons.append({
                'type': 'ineq',
                'fun': lambda v, idx=i: v[2*idx+1] - v[2*n + idx],
                'jac': lambda v, idx=i: np.array([1.0 if k == 2*idx+1 else (-1.0 if k == 2*n + idx else 0.0) for k in range(3*n)])
            })
            # 1 - y_i - r_i >= 0
            cons.append({
                'type': 'ineq',
                'fun': lambda v, idx=i: 1.0 - v[2*idx+1] - v[2*n + idx],
                'jac': lambda v, idx=i: np.array([-1.0 if k == 2*idx+1 else (-1.0 if k == 2*n + idx else 0.0) for k in range(3*n)])
            })
            # r_i >= 1e-4
            cons.append({
                'type': 'ineq',
                'fun': lambda v, idx=i: v[2*n + idx] - 1e-4,
                'jac': lambda v, idx=i: np.array([1.0 if k == 2*n + idx else 0.0 for k in range(3*n)])
            })

        # 2. Pairwise distance constraints: dist(c_i, c_j)^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def dist_ineq(v, idx1=i, idx2=j):
                    dx = v[2*idx1] - v[2*idx2]
                    dy = v[2*idx1+1] - v[2*idx2+1]
                    rs = v[2*n + idx1] + v[2*n + idx2]
                    return dx*dx + dy*dy - rs*rs

                def dist_jac(v, idx1=i, idx2=j):
                    g = np.zeros(3*n)
                    dx = v[2*idx1] - v[2*idx2]
                    dy = v[2*idx1+1] - v[2*idx2+1]
                    rs = v[2*n + idx1] + v[2*n + idx2]
                    
                    g[2*idx1] = 2 * dx
                    g[2*idx1+1] = 2 * dy
                    g[2*idx2] = -2 * dx
                    g[2*idx2+1] = -2 * dy
                    g[2*n + idx1] = -2 * rs
                    g[2*n + idx2] = -2 * rs
                    return g

                cons.append({'type': 'ineq', 'fun': dist_ineq, 'jac': dist_jac})
        return cons

    constraints = make_constraints(n)
    layouts = get_initial_layouts(n)

    best_centers = None
    best_radii = None
    best_score = -1.0

    def make_valid(centers, radii):
        # Scale down radii slightly to ensure strict validity
        c = centers.copy()
        r = radii.copy()
        for _ in range(10):
            valid = True
            # Check bounds
            for i in range(n):
                r[i] = min(r[i], c[i, 0], 1 - c[i, 0], c[i, 1], 1 - c[i, 1])
                if r[i] < 0:
                    r[i] = 1e-4
            # Check pairs
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    rs = r[i] + r[j]
                    if d < rs:
                        valid = False
                        factor = d / rs * 0.999999
                        r[i] *= factor
                        r[j] *= factor
            if valid:
                break
        return c, r

    # Try layouts and optimisations
    for init_c, init_r in layouts:
        if time.perf_counter() - start_time > time_budget - 0.5:
            break
            
        # Ensure initial layout is feasible by shrinking radii if needed
        init_c, init_r = make_valid(init_c, init_r)
        x0 = pack_to_vars(init_c, init_r)
        
        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_grad,
                constraints=constraints,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                cand_c, cand_r = vars_to_pack(res.x, n)
                cand_c, cand_r = make_valid(cand_c, cand_r)
                score = np.sum(cand_r)
                if score > best_score:
                    best_score = score
                    best_centers = cand_c
                    best_radii = cand_r
        except Exception:
            pass

    # Fallback if nothing succeeded
    if best_centers is None:
        best_centers, best_radii = layouts[0]
        best_centers, best_radii = make_valid(best_centers, best_radii)

    # Final rigorous validity pass
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
