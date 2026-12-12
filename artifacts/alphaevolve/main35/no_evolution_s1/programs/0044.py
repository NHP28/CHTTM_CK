"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def time_left():
        return time_budget - (time.perf_counter() - start_time)

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii slightly to ensure no overlap violations due to float precision
        for _ in range(5):
            changed = False
            for i in range(n):
                # Boundary constraints
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        scale = d / (radii[i] + radii[j])
                        radii[i] *= scale * 0.9999
                        radii[j] *= scale * 0.9999
                        changed = True
            if not changed:
                break
        return centers, radii

    def objective(x):
        # x contains [c_0_x, c_0_y, r_0, ..., c_{n-1}_x, c_{n-1}_y, r_{n-1}]
        # We want to maximize sum of radii, so minimize negative sum
        rs = x[2::3]
        return -np.sum(rs)

    def jac_objective(x):
        jac = np.zeros_like(x)
        jac[2::3] = -1.0
        return jac

    def get_constraints():
        cons = []
        # Boundary constraints: r <= c_x <= 1-r, r <= c_y <= 1-r
        # i.e., c_x - r >= 0, 1 - r - c_x >= 0, etc.
        for i in range(n):
            def make_bound_ineq(idx, mode):
                # mode: 0: cx - r >= 0, 1: 1 - cx - r >= 0, 2: cy - r >= 0, 3: 1 - cy - r >= 0
                if mode == 0:
                    return lambda x: x[3*idx] - x[3*idx+2]
                elif mode == 1:
                    return lambda x: 1.0 - x[3*idx] - x[3*idx+2]
                elif mode == 2:
                    return lambda x: x[3*idx+1] - x[3*idx+2]
                else:
                    return lambda x: 1.0 - x[3*idx+1] - x[3*idx+2]
            
            def make_bound_jac(idx, mode):
                j = np.zeros(3 * n)
                if mode == 0:
                    j[3*idx] = 1.0; j[3*idx+2] = -1.0
                elif mode == 1:
                    j[3*idx] = -1.0; j[3*idx+2] = -1.0
                elif mode == 2:
                    j[3*idx+1] = 1.0; j[3*idx+2] = -1.0
                else:
                    j[3*idx+1] = -1.0; j[3*idx+2] = -1.0
                return lambda x: j

            for m in range(4):
                cons.append({'type': 'ineq', 'fun': make_bound_ineq(i, m), 'jac': make_bound_jac(i, m)})

        # Distance constraints between pairs
        for i in range(n):
            for j in range(i + 1, n):
                def make_dist_ineq(i, j):
                    return lambda x: np.linalg.norm(x[3*i:3*i+2] - x[3*j:3*j+2]) - (x[3*i+2] + x[3*j+2])
                
                def make_dist_jac(i, j):
                    def jac(x):
                        j_arr = np.zeros(3 * n)
                        diff = x[3*i:3*i+2] - x[3*j:3*j+2]
                        dist = np.linalg.norm(diff)
                        if dist > 1e-12:
                            unit = diff / dist
                            j_arr[3*i:3*i+2] = unit
                            j_arr[3*j:3*j+2] = -unit
                        j_arr[3*i+2] = -1.0
                        j_arr[3*j+2] = -1.0
                        return j_arr
                    return jac

                cons.append({'type': 'ineq', 'fun': make_dist_ineq(i, j), 'jac': make_dist_jac(i, j)})
        return cons

    def generate_candidate(seed):
        rng = np.random.default_rng(seed)
        # Try a few structural layouts
        layout_type = seed % 3
        if layout_type == 0:
            # Hex-like grid
            k = int(np.ceil(np.sqrt(n)))
            cs = []
            rs = []
            dx = 1.0 / (k + 1)
            dy = 1.0 / (k + 1)
            for i in range(k):
                for j in range(k):
                    if len(cs) < n:
                        cx = (i + 1) * dx + (0.05 * rng.random() - 0.025)
                        cy = (j + 1) * dy + (0.05 * rng.random() - 0.025)
                        cs.append([cx, cy])
                        rs.append(min(dx, dy) * 0.4)
            centers = np.array(cs[:n])
            radii = np.array(rs[:n])
        elif layout_type == 1:
            # Emphasize corners/edges and interior
            centers = rng.uniform(0.2, 0.8, size=(n, 2))
            radii = rng.uniform(0.02, 0.08, size=n)
            # Fix some near boundaries
            if n > 0: centers[0] = [0.1, 0.1]; radii[0] = 0.09
            if n > 1: centers[1] = [0.9, 0.1]; radii[1] = 0.09
            if n > 2: centers[2] = [0.1, 0.9]; radii[2] = 0.09
            if n > 3: centers[3] = [0.9, 0.9]; radii[3] = 0.09
        else:
            # Random uniform layout with smaller initial radii
            centers = rng.uniform(0.15, 0.85, size=(n, 2))
            radii = np.full(n, 0.03)

        centers, radii = make_valid(centers, radii)
        x0 = np.empty(3 * n)
        x0[0::3] = centers[:, 0]
        x0[1::3] = centers[:, 1]
        x0[2::3] = radii
        return x0

    best_score = -1.0
    best_centers = None
    best_radii = None

    cons = get_constraints()
    
    seed = 0
    while time_left() > 0.2:
        x0 = generate_candidate(seed)
        seed += 1
        
        # Bounds for variables: 0 <= cx <= 1, 0 <= cy <= 1, 0 < r <= 0.5
        bounds = []
        for _ in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
            bounds.append((1e-4, 0.5))

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=jac_objective,
                constraints=cons,
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                score = -res.fun
                centers = np.column_stack((res.x[0::3], res.x[1::3]))
                radii = res.x[2::3]
                centers, radii = make_valid(centers, radii)
                current_score = np.sum(radii)
                if current_score > best_score:
                    best_score = current_score
                    best_centers = centers
                    best_radii = radii
        except Exception:
            pass

    if best_centers is None:
        # Fallback
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.9)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
