"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_constraints(n):
        cons = []
        # Containment constraints: x - r >= 0, 1 - x - r >= 0, y - r >= 0, 1 - y - r >= 0
        for i in range(n):
            def c_xmin(vars, idx=i): return vars[3*idx] - vars[3*idx+2]
            def c_xmax(vars, idx=i): return 1.0 - vars[3*idx] - vars[3*idx+2]
            def c_ymin(vars, idx=i): return vars[3*idx+1] - vars[3*idx+2]
            def c_ymax(vars, idx=i): return 1.0 - vars[3*idx+1] - vars[3*idx+2]
            cons.append({'type': 'ineq', 'fun': c_xmin})
            cons.append({'type': 'ineq', 'fun': c_xmax})
            cons.append({'type': 'ineq', 'fun': c_ymin})
            cons.append({'type': 'ineq', 'fun': c_ymax})
        
        # Overlap constraints: dist^2 - (r_i + r_j)^2 >= 0
        for i in range(n):
            for j in range(i + 1, n):
                def c_overlap(vars, ii=i, jj=j):
                    dx = vars[3*ii] - vars[3*jj]
                    dy = vars[3*ii+1] - vars[3*jj+1]
                    dist_sq = dx*dx + dy*dy
                    min_dist = vars[3*ii+2] + vars[3*jj+2]
                    return dist_sq - min_dist*min_dist
                cons.append({'type': 'ineq', 'fun': c_overlap})
        return cons

    constraints = get_constraints(n)

    def objective(vars):
        # We want to maximize sum of radii, so minimize negative sum
        return -np.sum(vars[2::3])

    def objective_grad(vars):
        grad = np.zeros_like(vars)
        grad[2::3] = -1.0
        return grad

    def make_valid(centers, radii):
        # Shrink/shift slightly to ensure complete validity
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Iterative overlap resolution
        for _ in range(50):
            updated = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        updated = True
                        if d < 1e-9:
                            dir = np.array([1.0, 0.0])
                        else:
                            dir = (centers[j] - centers[i]) / d
                        overlap = min_d - d
                        shift = dir * (overlap * 0.5 + 1e-6)
                        centers[i] -= shift
                        centers[j] += shift
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            if not updated:
                break
        return centers, radii

    def generate_initial_layouts(n):
        layouts = []

        # 1. Square grid with varying base radius
        k = int(np.ceil(np.sqrt(n)))
        r_grid = 0.4 / k
        c = []
        for i in range(k):
            for j in range(k):
                if len(c) < n:
                    c.append([(i + 0.5) / k, (j + 0.5) / k])
        layouts.append((np.array(c), np.full(n, r_grid)))

        # 2. Hexagonal-like arrangement
        c = []
        y = 0.05
        row = 0
        while len(c) < n:
            x_step = 0.15
            x = 0.05 if row % 2 == 0 else 0.125
            while x < 0.95 and len(c) < n:
                c.append([x, y])
                x += x_step
            y += 0.13
            row += 1
        layouts.append((np.array(c[:n]), np.full(n, 0.06)))

        # 3. Corner/edge heavy with some small interior
        c = []
        r = []
        # Corners
        c.append([0.15, 0.15]); r.append(0.12)
        c.append([0.85, 0.15]); r.append(0.12)
        c.append([0.15, 0.85]); r.append(0.12)
        c.append([0.85, 0.85]); r.append(0.12)
        # Edges
        c.append([0.5, 0.1]); r.append(0.09)
        c.append([0.5, 0.9]); r.append(0.09)
        c.append([0.1, 0.5]); r.append(0.09)
        c.append([0.9, 0.5]); r.append(0.09)
        # Fill rest randomly/uniformly
        while len(c) < n:
            c.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            r.append(0.05)
        layouts.append((np.array(c[:n]), np.array(r[:n])))

        # 4. Concentric ring + center
        c = [[0.5, 0.5]]
        r = [0.1]
        num_ring = n - 1
        for i in range(num_ring):
            angle = 2 * np.pi * i / num_ring
            dist = 0.35
            c.append([0.5 + dist * np.cos(angle), 0.5 + dist * np.sin(angle)])
            r.append(0.07)
        layouts.append((np.array(c), np.array(r)))

        return layouts

    best_score = -1.0
    best_centers = None
    best_radii = None

    layouts = generate_initial_layouts(n)
    
    # Add perturbed versions
    extra_layouts = []
    for centers, radii in layouts:
        for _ in range(3):
            p_centers = centers + np.random.normal(0, 0.02, centers.shape)
            p_radii = radii * np.random.uniform(0.8, 1.2, radii.shape)
            p_centers, p_radii = make_valid(p_centers, p_radii)
            extra_layouts.append((p_centers, p_radii))
    layouts.extend(extra_layouts)

    layout_idx = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        if layout_idx >= len(layouts):
            # Generate more random layouts if we exhausted the list
            c = np.random.uniform(0.1, 0.9, (n, 2))
            r = np.random.uniform(0.03, 0.08, (n,))
            c, r = make_valid(c, r)
            current_layout = (c, r)
        else:
            current_layout = layouts[layout_idx]
            layout_idx += 1

        centers, radii = current_layout
        # Ensure strictly feasible start
        centers, radii = make_valid(centers, radii)
        
        x0 = np.empty(3 * n)
        x0[0::3] = centers[:, 0]
        x0[1::3] = centers[:, 1]
        x0[2::3] = np.maximum(radii, 0.01)

        # Bounds: x, y in [0, 1], r in [0.001, 0.5]
        bounds = []
        for _ in range(n):
            bounds.extend([(0.0, 1.0), (0.0, 1.0), (0.001, 0.5)])

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=objective_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 120, 'ftol': 1e-6}
            )

            if res.success or res.fun < -best_score:
                cand_centers = np.column_stack((res.x[0::3], res.x[1::3]))
                cand_radii = res.x[2::3]
                
                # Final strict feasibility pass
                cand_centers, cand_radii = make_valid(cand_centers, cand_radii)
                score = np.sum(cand_radii)
                
                if score > best_score:
                    best_score = score
                    best_centers = cand_centers
                    best_radii = cand_radii
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        best_centers = np.array([[(i + 0.5) / k, (j + 0.5) / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
