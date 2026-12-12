"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def is_valid(centers, radii):
        if len(centers) != n or len(radii) != n:
            return False
        if np.any(radii <= 0) or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)):
            return False
        # Bounds check
        if np.any(centers[:, 0] - radii < -1e-9) or np.any(centers[:, 0] + radii > 1 + 1e-9):
            return False
        if np.any(centers[:, 1] - radii < -1e-9) or np.any(centers[:, 1] + radii > 1 + 1e-9):
            return False
        # Overlap check
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = radii[:, None] + radii[None, :]
        if np.any(dist < r_sum - 1e-9):
            return False
        return True

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1 - radii[:, None])
        for _ in range(20):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, 0)
            r_sum = radii[:, None] + radii[None, :]
            viol = r_sum - dist
            np.fill_diagonal(viol, 0)
            max_viol = np.max(viol)
            if max_viol <= 1e-12:
                break
            # Scale radii slightly down
            radii *= 0.995
        # Final safety shrink
        for _ in range(50):
            if is_valid(centers, radii):
                break
            radii *= 0.99
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        
        # 1. Hexagonal-ish grid with varying radii
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) >= n:
                    break
                x = (2 * i + 1) * (1.0 / (2 * k))
                y = (2 * j + 1) * (1.0 / (2 * k))
                # Add some asymmetry in radii
                r = r_base * (0.8 + 0.4 * np.sin(i + j))
                centers.append([x, y])
                radii.append(r)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        # 2. Corner and edge weighted layout (larger circles at corners/edges)
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        # Place some near corners
        corners = np.array([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85],
                            [0.5, 0.15], [0.15, 0.5], [0.85, 0.5], [0.5, 0.85]])
        for i in range(min(n, len(corners))):
            centers[i] = corners[i]
        radii = np.random.uniform(0.03, 0.08, size=n)
        for i in range(min(n, len(corners))):
            radii[i] = 0.08
        layouts.append((centers, radii))

        # 3. Concentric / ring structures
        centers = []
        radii = []
        # Center circle
        centers.append([0.5, 0.5])
        radii.append(0.12)
        # Ring 1
        for i in range(6):
            if len(centers) >= n: break
            angle = i * 2 * np.pi / 6
            centers.append([0.5 + 0.25 * np.cos(angle), 0.5 + 0.25 * np.sin(angle)])
            radii.append(0.08)
        # Ring 2 / fillers
        while len(centers) < n:
            centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
            radii.append(0.05)
        layouts.append((np.array(centers[:n]), np.array(radii[:n])))

        return layouts

    best_centers, best_radii = None, None
    best_score = -1.0

    layouts = generate_initial_layouts()
    
    # Also add perturbed variants
    extra_layouts = []
    for c, r in layouts:
        for _ in range(3):
            cp = c + np.random.normal(0, 0.02, size=c.shape)
            rp = r * np.random.uniform(0.9, 1.1, size=r.shape)
            extra_layouts.append((cp, rp))
    layouts.extend(extra_layouts)

    for init_centers, init_radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        init_centers, init_radii = make_valid(init_centers, init_radii)
        
        x0 = np.hstack([init_centers.flatten(), init_radii])
        
        # Objective: maximize sum of radii -> minimize negative sum
        def objective(x):
            r = x[2*n:]
            return -np.sum(r)

        def obj_grad(x):
            grad = np.zeros_like(x)
            grad[2*n:] = -1.0
            return grad

        # Constraints
        cons = []
        
        # 1. Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        # x_i - r_i >= 0 => x_i - r_i
        for i in range(n):
            def c_xmin(x, i=i): return x[i] - x[2*n + i]
            def c_xmax(x, i=i): return 1 - x[i] - x[2*n + i]
            def c_ymin(x, i=i): return x[n + i] - x[2*n + i]
            def c_ymax(x, i=i): return 1 - x[n + i] - x[2*n + i]
            def c_rmin(x, i=i): return x[2*n + i] - 1e-4
            
            cons.append({'type': 'ineq', 'fun': c_xmin})
            cons.append({'type': 'ineq', 'fun': c_xmax})
            cons.append({'type': 'ineq', 'fun': c_ymin})
            cons.append({'type': 'ineq', 'fun': c_ymax})
            cons.append({'type': 'ineq', 'fun': c_rmin})

        # 2. Pairwise distance constraints: dist(c_i, c_j) >= r_i + r_j
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            def c_dist(x, i=i, j=j):
                xi, yi = x[i], x[n + i]
                xj, yj = x[j], x[n + j]
                ri, rj = x[2*n + i], x[2*n + j]
                return np.sqrt((xi - xj)**2 + (yi - yj)**2) - (ri + rj)
            cons.append({'type': 'ineq', 'fun': c_dist})

        # Bounds for variables
        bounds = [(0, 1)] * (2 * n) + [(1e-4, 0.5)] * n

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=cons,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.nit > 0:
                cur_centers = res.x[:2*n].reshape(n, 2)
                cur_radii = res.x[2*n:]
                cur_centers, cur_radii = make_valid(cur_centers, cur_radii)
                
                if is_valid(cur_centers, cur_radii):
                    score = np.sum(cur_radii)
                    if score > best_score:
                        best_score = score
                        best_centers = cur_centers.copy()
                        best_radii = cur_radii.copy()
        except Exception:
            continue

    if best_centers is None or not is_valid(best_centers, best_radii):
        # Fallback to simple grid valid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_centers, best_radii = make_valid(centers, radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
