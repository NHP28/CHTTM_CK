"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layouts(n):
        layouts = []
        
        # Layout 1: Hexagonal-ish packing
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        xs = np.linspace(0.1, 0.9, cols)
        ys = np.linspace(0.1, 0.9, rows)
        c = []
        for y in ys:
            for x in xs:
                c.append([x, y])
        centers = np.array(c[:n])
        # Add slight jitter
        centers += np.random.uniform(-0.02, 0.02, centers.shape)
        centers = np.clip(centers, 0.1, 0.9)
        radii = np.full(n, 0.08)
        layouts.append((centers, radii))
        
        # Layout 2: Concentric/layered + random
        np.random.seed(42)
        centers = np.random.uniform(0.15, 0.85, (n, 2))
        radii = np.full(n, 0.05) + np.random.uniform(0.01, 0.04, n)
        layouts.append((centers, radii))
        
        # Layout 3: Corner biased (larger radii in corners)
        centers = np.zeros((n, 2))
        radii = np.zeros(n)
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for i in range(min(4, n)):
            centers[i] = corners[i]
            radii[i] = 0.12
        for i in range(4, n):
            centers[i] = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
            radii[i] = 0.06
        layouts.append((centers, radii))
        
        return layouts

    def objective(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        # We want to maximize sum of radii, so minimize negative sum
        return -np.sum(x[2*n:])

    def optimize_layout(centers, radii):
        x0 = np.concatenate([centers.flatten(), radii])
        
        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.001, 0.499)) # x_i
            bounds.append((0.001, 0.499)) # y_i
        for i in range(n):
            bounds.append((0.001, 0.45))  # r_i
            
        constraints = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i and r_i <= y_i <= 1 - r_i
        # Equivalent to: x_i - r_i >= 0, 1 - r_i - x_i >= 0, etc.
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n + i]})
            # 1 - r_i - x_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*n + i] - x[2*i]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n + i]})
            # 1 - r_i - y_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*n + i] - x[2*i+1]})
            
        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                constraints.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n + i] + x[2*n + j])
                })
                
        # Run SLSQP with limited iterations to fit time budget
        res = scipy.optimize.minimize(
            objective, x0, method='SLSQP', bounds=bounds, constraints=constraints,
            options={'maxiter': 100, 'ftol': 1e-6}
        )
        
        if res.success or res.fun < 0:
            opt_x = res.x
            opt_centers = opt_x[:2*n].reshape((n, 2))
            opt_radii = opt_x[2*n:]
            return opt_centers, opt_radii
        else:
            return centers, radii

    def make_valid(centers, radii):
        # Enforce exact validity and push slightly inward if needed
        # First fix boundary
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r, 1.0 - r)
            centers[i, 1] = np.clip(centers[i, 1], r, 1.0 - r)
            
        # Fix overlaps by scaling down radii slightly if needed
        for _ in range(20):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d - 1e-12:
                        factor = d / min_d * 0.9999
                        radii[i] *= factor
                        radii[j] *= factor
                        changed = not changed
            if not changed:
                break
                
        # Final boundary clip & radius validation
        for i in range(n):
            radii[i] = max(radii[i], 1e-5)
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            
        return centers, radii

    layouts = generate_initial_layouts(n)
    best_centers, best_radii = layouts[0]
    best_score = -1.0
    
    # Try optimizing layouts within time budget
    for centers, radii in layouts:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        try:
            c_opt, r_opt = optimize_layout(centers, radii)
            c_opt, r_opt = make_valid(c_opt, r_opt)
            score = np.sum(r_opt)
            if score > best_score:
                best_score = score
                best_centers, best_radii = c_opt, r_opt
        except Exception:
            pass
            
    # Also include a simple deterministic fallback layout
    if best_score < 0:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
