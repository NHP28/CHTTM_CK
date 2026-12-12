"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def generate_seed_layouts(n):
        seeds = []
        
        # Seed 1: Hexagonal-ish lattice with varied radii (larger corners)
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        c = []
        for x in xs:
            for y in ys:
                c.append([x, y])
        c = np.array(c[:n])
        r = np.full(n, 0.5 / k * 0.9)
        # Make corner/edge ones larger
        for i in range(n):
            dist_edge = min(c[i,0], c[i,1], 1-c[i,0], 1-c[i,1])
            if dist_edge < 0.2:
                r[i] = min(0.18, dist_edge * 0.95)
        seeds.append((c, r))

        # Seed 2: Concentric/ring layers + corners
        c = []
        r = []
        # 4 corners
        corners = [[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85]]
        for pt in corners[:min(n, 4)]:
            c.append(pt)
            r.append(0.12)
        # Fill rest
        while len(c) < n:
            pt = [np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)]
            c.append(pt)
            r.append(0.06)
        seeds.append((np.array(c), np.array(r)))

        # Seed 3: Random valid
        c = np.random.uniform(0.15, 0.85, size=(n, 2))
        r = np.full(n, 0.05)
        seeds.append((c, r))

        return seeds

    def pack_to_vec(c, r):
        return np.concatenate([c.flatten(), r])

    def vec_to_pack(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        return centers, radii

    def objective(x):
        centers, radii = vec_to_pack(x)
        return -np.sum(radii)

    def obj_grad(x):
        centers, radii = vec_to_pack(x)
        grad = np.zeros_like(x)
        grad[2*n:] = -1.0
        return grad

    def get_constraints():
        cons = []
        # Containment constraints: x_i - r_i >= 0, 1 - x_i - r_i >= 0, etc.
        for i in range(n):
            def make_contain_lower_x(i):
                return lambda x: x[2*i] - x[2*n+i]
            def make_contain_upper_x(i):
                return lambda x: 1.0 - x[2*i] - x[2*n+i]
            def make_contain_lower_y(i):
                return lambda x: x[2*i+1] - x[2*n+i]
            def make_contain_upper_y(i):
                return lambda x: 1.0 - x[2*i+1] - x[2*n+i]
            
            cons.append({'type': 'ineq', 'fun': make_contain_lower_x(i)})
            cons.append({'type': 'ineq', 'fun': make_contain_upper_x(i)})
            cons.append({'type': 'ineq', 'fun': make_contain_lower_y(i)})
            cons.append({'type': 'ineq', 'fun': make_contain_upper_y(i)})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                def make_overlap(i, j):
                    return lambda x: np.hypot(x[2*i] - x[2*j], x[2*i+1] - x[2*j+1]) - (x[2*n+i] + x[2*n+j])
                cons.append({'type': 'ineq', 'fun': make_overlap(i, j)})
        return cons

    constraints = get_constraints()

    best_centers = None
    best_radii = None
    best_score = -1.0

    seeds = generate_seed_layouts(n)
    # Add random variations
    for _ in range(5):
        c, r = seeds[0]
        c = np.clip(c + np.random.normal(0, 0.03, c.shape), 0.1, 0.9)
        r = np.clip(r * np.random.uniform(0.8, 1.2, r.shape), 0.02, 0.2)
        seeds.append((c, r))

    for idx, (c_init, r_init) in enumerate(seeds):
        if time.perf_counter() - start_time > time_budget * 0.8:
            break

        # Ensure initial is valid
        r_init = np.clip(r_init, 0.01, 0.25)
        for i in range(n):
            r_init[i] = min(r_init[i], c_init[i,0], 1-c_init[i,0], c_init[i,1], 1-c_init[i,1])
        
        x0 = pack_to_vec(c_init, r_init)

        # Bounds: centers in [0, 1], radii in [0.001, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )

            if res.success or res.fun < 0:
                c_opt, r_opt = vec_to_pack(res.x)
                score = -res.fun
                if score > best_score:
                    # Verify validity
                    valid = True
                    r_opt = np.maximum(r_opt, 1e-9)
                    for i in range(n):
                        if c_opt[i,0] - r_opt[i] < -1e-9 or c_opt[i,0] + r_opt[i] > 1.0 + 1e-9:
                            valid = False
                        if c_opt[i,1] - r_opt[i] < -1e-9 or c_opt[i,1] + r_opt[i] > 1.0 + 1e-9:
                            valid = False
                    for i in range(n):
                        for j in range(i + 1, n):
                            d = np.hypot(c_opt[i,0]-c_opt[j,0], c_opt[i,1]-c_opt[j,1])
                            if d < r_opt[i] + r_opt[j] - 1e-9:
                                valid = False
                    if valid:
                        best_score = score
                        best_centers = c_opt.copy()
                        best_radii = r_opt.copy()
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safe shrink to guarantee strict validity
    for i in range(n):
        best_radii[i] = min(best_radii[i], best_centers[i,0], 1-best_centers[i,0], best_centers[i,1], 1-best_centers[i,1])
    for i in range(n):
        for j in range(i + 1, n):
            d = np.hypot(best_centers[i,0]-best_centers[j,0], best_centers[i,1]-best_centers[j,1])
            s = best_radii[i] + best_radii[j]
            if d < s:
                factor = d / s * 0.999999
                best_radii[i] *= factor
                best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
