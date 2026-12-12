"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()
    
    # Fallback initial packing
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / k
    best_centers = np.array([[(2 * i + 1) * r_init, (2 * j + 1) * r_init] for i in range(k) for j in range(k)][:n])
    best_radii = np.full(n, r_init)
    best_score = np.sum(best_radii)

    def is_valid(c, r):
        # Check boundary
        if np.any(c - r < -1e-8) or np.any(c + r > 1 + 1e-8):
            return False
        # Check pairwise distances
        diff = c[:, None, :] - c[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_sum = r[:, None] + r[None, :]
        if np.any(dist < r_sum - 1e-8):
            return False
        return True

    def make_valid(c, r):
        # Clip to boundaries
        r = np.maximum(r, 1e-5)
        c[:, 0] = np.clip(c[:, 0], r, 1 - r)
        c[:, 1] = np.clip(c[:, 1], r, 1 - r)
        # Fix overlaps by iterative scaling/pushing
        for _ in range(100):
            changed = False
            diff = c[:, None, :] - c[None, :, :]
            dist = np.maximum(1e-12, np.sqrt(np.sum(diff**2, axis=-1)))
            np.fill_diagonal(dist, 0)
            r_sum = r[:, None] + r[None, :]
            overlap = r_sum - dist
            np.fill_diagonal(overlap, 0)
            overlap = np.maximum(0, overlap)
            if np.max(overlap) < 1e-9:
                break
            # Shrink radii slightly if needed
            r = np.minimum(r, np.min(dist / 2, axis=1) * 0.999)
            # Push apart overlapping
            for i in range(n):
                for j in range(i + 1, n):
                    d = dist[i, j]
                    req = r[i] + r[j]
                    if d < req and d > 0:
                        unit = diff[i, j] / d
                        shift = (req - d) * 0.5
                        c[i] += unit * shift
                        c[j] -= unit * shift
            c[:, 0] = np.clip(c[:, 0], r, 1 - r)
            c[:, 1] = np.clip(c[:, 1], r, 1 - r)
        return c, r

    def generate_initial_layouts():
        layouts = []
        
        # Layout 1: Perturbed grid with varying sizes
        np.random.seed(42)
        c = best_centers.copy() + np.random.uniform(-0.01, 0.01, (n, 2))
        r = np.linspace(0.08, 0.04, n)
        np.random.shuffle(r)
        layouts.append((c, r))

        # Layout 2: Hexagonal-ish structure
        c_list = []
        rows = int(np.ceil(np.sqrt(n)))
        for i in range(rows):
            cols = rows if i % 2 == 0 else rows - 1
            for j in range(cols):
                if len(c_list) >= n:
                    break
                x = (j + 0.5 * (i % 2) + 0.5) / (rows + 0.5)
                y = (i + 0.5) / rows
                c_list.append([x, y])
        while len(c_list) < n:
            c_list.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
        c = np.array(c_list[:n])
        r = np.ones(n) * 0.05
        layouts.append((c, r))

        # Layout 3: Concentric / cluster
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radii_dist = np.linspace(0.1, 0.4, n)
        c = np.column_stack([0.5 + radii_dist * np.cos(angles), 0.5 + radii_dist * np.sin(angles)])
        r = np.linspace(0.06, 0.03, n)
        layouts.append((c, r))

        return layouts

    # Optimization objective and constraints for SLSQP
    # Variables: x (n), y (n), r (n) -> total 3n
    def objective(x):
        return -np.sum(x[2*n:])

    def objective_grad(x):
        grad = np.zeros(3*n)
        grad[2*n:] = -1.0
        return grad

    def constraints(x):
        cx = x[:n]
        cy = x[n:2*n]
        cr = x[2*n:]
        
        cons = []
        # Boundary constraints: r <= cx <= 1-r -> cx - r >= 0, 1 - r - cx >= 0
        cons.append(cx - cr)
        cons.append(1 - cr - cx)
        cons.append(cy - cr)
        cons.append(1 - cr - cy)
        cons.append(cr - 1e-4) # min radius
        
        # Distance constraints: dist(i, j) >= r_i + r_j -> dist^2 >= (r_i + r_j)^2
        for i in range(n):
            for j in range(i + 1, n):
                dx = cx[i] - cx[j]
                dy = cy[i] - cy[j]
                d2 = dx*dx + dy*dy
                r_sum = cr[i] + cr[j]
                cons.append(d2 - r_sum*r_sum)
                
        return np.concatenate(cons)

    layouts = generate_initial_layouts()
    
    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        c_init, r_init = make_valid(c_init, r_init)
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])
        
        # Set bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        # Build sparse or full constraints for SLSQP
        # Since n=26, constraints count is reasonable (~360)
        cons_dict = {'type': 'ineq', 'fun': constraints}
        
        try:
            res = scipy.optimize.minimize(
                objective, 
                x0, 
                method='SLSQP', 
                jac=objective_grad,
                constraints=cons_dict, 
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.status in [3, 4]: # 3/4 are iteration limits which often yield valid states
                cx = res.x[:n]
                cy = res.x[n:2*n]
                cr = res.x[2*n:]
                c = np.column_stack([cx, cy])
                c, cr = make_valid(c, cr)
                if is_valid(c, cr):
                    score = np.sum(cr)
                    if score > best_score:
                        best_score = score
                        best_centers = c
                        best_radii = cr
        except Exception:
            continue

    # Final polish: maximize radii greedily while respecting constraints
    for _ in range(50):
        if time.perf_counter() - start_time > time_budget * 0.95:
            break
        # Try scaling all radii up slightly
        scale = 1.002
        test_r = best_radii * scale
        c, test_r = make_valid(best_centers.copy(), test_r)
        if is_valid(c, test_r):
            score = np.sum(test_r)
            if score > best_score:
                best_score = score
                best_centers = c
                best_radii = test_r
        else:
            break

    # Ensure strictly valid final output
    best_centers, best_radii = make_valid(best_centers, best_radii)
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
