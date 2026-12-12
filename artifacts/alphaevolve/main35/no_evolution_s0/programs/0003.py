"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout(n, mode=0):
        centers = []
        radii = []
        if mode == 0:
            # Hexagonal-ish packing
            rows = int(np.ceil(np.sqrt(n)))
            cols = int(np.ceil(n / rows))
            r = 0.5 / max(rows, cols) * 0.9
            for i in range(rows):
                for j in range(cols):
                    if len(centers) >= n: break
                    dx = r * np.sqrt(3) if (i % 2 == 1) else 0.0
                    x = r + j * 2 * r * np.sqrt(3) / 2 + dx
                    y = r + i * 1.5 * r
                    if x + r <= 1.0 and y + r <= 1.0:
                        centers.append([x, y])
                        radii.append(r)
            while len(centers) < n:
                centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
                radii.append(0.05)
        elif mode == 1:
            # Bi-modal: large in corners/edges, smaller inside
            centers = []
            radii = []
            # 4 corners
            corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
            for c in corners[:min(n, 4)]:
                centers.append(c)
                radii.append(0.12)
            while len(centers) < n:
                centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
                radii.append(0.06)
        else:
            # Random perturb
            angles = np.linspace(0, 2*np.pi, n, endpoint=False)
            rad = 0.35
            for a in angles:
                centers.append([0.5 + rad * np.cos(a) + np.random.normal(0, 0.02),
                                0.5 + rad * np.sin(a) + np.random.normal(0, 0.02)])
                radii.append(0.08)
        
        centers = np.clip(np.array(centers), 0.1, 0.9)
        radii = np.clip(np.array(radii), 0.01, 0.25)
        return centers, radii

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vector_to_pack(x_vec, n):
        centers = x_vec[:2*n].reshape((n, 2))
        radii = x_vec[2*n:]
        return centers, radii

    def objective(x_vec):
        # Maximize sum of radii -> Minimize negative sum
        return -np.sum(x_vec[2*n:])

    best_val = -1.0
    best_centers = None
    best_radii = None

    modes = 3
    attempt = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        mode = attempt % modes
        centers_init, radii_init = generate_initial_layout(n, mode=mode)
        
        # Add some random jitter if not first attempt of this mode
        if attempt >= modes:
            centers_init += np.random.normal(0, 0.05, centers_init.shape)
            radii_init += np.random.normal(0, 0.01, radii_init.shape)

        x0 = pack_to_vector(centers_init, radii_init)

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.001, 0.999)) # x
            bounds.append((0.001, 0.999)) # y
        for i in range(n):
            bounds.append((0.001, 0.5))   # r

        # Constraints
        constraints = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        def make_bound_constr(idx):
            return [
                {'type': 'ineq', 'fun': lambda x: x[2*n + idx] - x[2*idx]},      # x_i - r_i >= 0
                {'type': 'ineq', 'fun': lambda x: (1.0 - x[2*idx]) - x[2*n + idx]}, # 1 - x_i - r_i >= 0
                {'type': 'ineq', 'fun': lambda x: x[2*n + idx] - x[2*idx + 1]},    # y_i - r_i >= 0
                {'type': 'ineq', 'fun': lambda x: (1.0 - x[2*idx + 1]) - x[2*n + idx]} # 1 - y_i - r_i >= 0
            ]
        
        for i in range(n):
            for c in make_bound_constr(i):
                constraints.append(c)

        # Overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap_constr(i, j):
                    return {'type': 'ineq', 'fun': lambda x: np.sqrt((x[2*i] - x[2*j])**2 + (x[2*i+1] - x[2*j+1])**2) - (x[2*n+i] + x[2*n+j])}
                constraints.append(make_overlap_constr(i, j))

        try:
            res = scipy.optimize.minimize(
                objective, 
                x0, 
                method='SLSQP', 
                bounds=bounds, 
                constraints=constraints, 
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.status in [3, 4]: # 3/4 are iteration limit reached, still might be valid
                centers, radii = vector_to_pack(res.x, n)
                
                # Verify validity and strict compliance
                valid = True
                for i in range(n):
                    xi, yi = centers[i]
                    ri = radii[i]
                    if ri <= 0 or xi - ri < -1e-8 or xi + ri > 1.0 + 1e-8 or yi - ri < -1e-8 or yi + ri > 1.0 + 1e-8:
                        valid = False
                        break
                if valid:
                    for i in range(n):
                        for j in range(i + 1, n):
                            dist = np.linalg.norm(centers[i] - centers[j])
                            if dist < radii[i] + radii[j] - 1e-8:
                                valid = False
                                break
                        if not valid: break
                
                if valid:
                    # Slightly shrink radii to guarantee strict feasibility
                    radii = radii * 0.999
                    score = np.sum(radii)
                    if score > best_val:
                        best_val = score
                        best_centers = centers.copy()
                        best_radii = radii.copy()
        except Exception:
            pass

        attempt += 1

    if best_centers is not None:
        return best_centers, best_radii
    else:
        # Fallback to simple valid packing if optimization fails
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
