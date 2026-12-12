"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_initial_layout(layout_type):
        np.random.seed(hash(layout_type) % 2**32)
        if layout_type == 'hex':
            # Hexagonal-like arrangement
            k = int(np.ceil(np.sqrt(n)))
            centers = []
            radii = []
            for i in range(k):
                for j in range(k):
                    if len(centers) < n:
                        x = (i + 0.5 * (j % 2) + 0.5) / (k + 0.5)
                        y = (j + 0.5) / (k + 0.5)
                        x = np.clip(x, 0.1, 0.9)
                        y = np.clip(y, 0.1, 0.9)
                        centers.append([x, y])
                        radii.append(0.08)
            centers = np.array(centers[:n])
            radii = np.array(radii[:n])
        elif layout_type == 'corners_edges':
            # Large in corners, medium on edges, small inside
            centers = []
            radii = []
            # Corners
            corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
            c_radii = [0.14, 0.14, 0.14, 0.14]
            for c, r in zip(corners, c_radii):
                if len(centers) < n:
                    centers.append(c)
                    radii.append(r)
            # Edges
            edges = [[0.5, 0.1], [0.1, 0.5], [0.9, 0.5], [0.5, 0.9],
                     [0.3, 0.1], [0.7, 0.1], [0.3, 0.9], [0.7, 0.9],
                     [0.1, 0.3], [0.1, 0.7], [0.9, 0.3], [0.9, 0.7]]
            for c in edges:
                if len(centers) < n:
                    centers.append(c)
                    radii.append(0.09)
            # Fill remaining with smaller
            while len(centers) < n:
                centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
                radii.append(0.07)
            centers = np.array(centers[:n])
            radii = np.array(radii[:n])
        elif layout_type == 'ring':
            centers = []
            radii = []
            # Outer ring
            num_outer = min(n, 12)
            for i in range(num_outer):
                angle = 2 * np.pi * i / num_outer
                r_dist = 0.35
                x = 0.5 + r_dist * np.cos(angle)
                y = 0.5 + r_dist * np.sin(angle)
                centers.append([x, y])
                radii.append(0.1)
            # Inner
            while len(centers) < n:
                centers.append([0.5 + np.random.uniform(-0.1, 0.1), 0.5 + np.random.uniform(-0.1, 0.1)])
                radii.append(0.08)
            centers = np.array(centers[:n])
            radii = np.array(radii[:n])
        else:
            centers = np.random.uniform(0.2, 0.8, size=(n, 2))
            radii = np.full(n, 0.08)
            
        # Ensure initial validity (no overlaps, inside box)
        for i in range(n):
            radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            radii[i] = max(radii[i], 0.01)
        return centers, radii

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vector_to_pack(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    def objective(x):
        centers, radii = vector_to_pack(x)
        return -np.sum(radii)

    def obj_grad(x):
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    def constraints_fun(x):
        centers, radii = vector_to_pack(x)
        cons = []
        # Containment: r_i <= x_i <= 1-r_i, r_i <= y_i <= 1-r_i
        for i in range(n):
            xi, yi = centers[i]
            ri = radii[i]
            cons.append(xi - ri)
            cons.append(1 - ri - xi)
            cons.append(yi - ri)
            cons.append(1 - ri - yi)
            cons.append(ri - 0.001) # minimum radius
        
        # Non-overlap: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
        return np.array(cons)

    best_centers = None
    best_radii = None
    best_score = -1.0

    layout_types = ['hex', 'corners_edges', 'ring', 'random']
    layout_idx = 0

    while time.perf_counter() - start_time < time_budget - 0.3:
        l_type = layout_types[layout_idx % len(layout_types)]
        layout_idx += 1
        
        centers, radii = generate_initial_layout(l_type)
        if layout_idx > len(layout_types):
            # Perturb
            centers += np.random.normal(0, 0.02, size=centers.shape)
            centers = np.clip(centers, 0.1, 0.9)
            
        x0 = pack_to_vector(centers, radii)
        
        # Bounds for x, y, r
        bounds = []
        for i in range(n):
            bounds.append((0.001, 0.999)) # x
            bounds.append((0.001, 0.999)) # y
        for i in range(n):
            bounds.append((0.001, 0.5))   # r

        # Feasible initial radii reduction to ensure starting point is strictly feasible
        c_vals = constraints_fun(x0)
        if np.any(c_vals < 0):
            # shrink radii uniformly a bit
            x0[2*n:] *= 0.7

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints={'type': 'ineq', 'fun': constraints_fun},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.status in [3, 4]: # 3/4 are iteration limits, often good
                centers_opt, radii_opt = vector_to_pack(res.x)
                # Verify strict feasibility and compute score
                # Shrink slightly to guarantee validity against tolerance 1e-9
                radii_opt *= 0.9999
                
                # Check validity
                valid = True
                for i in range(n):
                    xi, yi = centers_opt[i]
                    ri = radii_opt[i]
                    if ri <= 0 or xi - ri < -1e-9 or xi + ri > 1 + 1e-9 or yi - ri < -1e-9 or yi + ri > 1 + 1e-9:
                        valid = False
                        break
                if valid:
                    for i in range(n):
                        for j in range(i + 1, n):
                            if np.linalg.norm(centers_opt[i] - centers_opt[j]) < radii_opt[i] + radii_opt[j] - 1e-9:
                                valid = False
                                break
                        if not valid:
                            break
                            
                if valid:
                    score = np.sum(radii_opt)
                    if score > best_score:
                        best_score = score
                        best_centers = centers_opt.copy()
                        best_radii = radii_opt.copy()
        except Exception:
            pass

        if time.perf_counter() - start_time > time_budget - 0.2:
            break

    if best_centers is None:
        # Fallback to simple grid if nothing succeeded
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safe shrink
    for i in range(n):
        xi, yi = best_centers[i]
        best_radii[i] = min(best_radii[i], xi, 1 - xi, yi, 1 - yi)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(best_centers[i] - best_centers[j])
            s = best_radii[i] + best_radii[j]
            if d < s:
                factor = d / s * 0.99999
                best_radii[i] *= factor
                best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
