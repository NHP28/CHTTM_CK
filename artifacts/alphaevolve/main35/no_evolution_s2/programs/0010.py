"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_valid_packing(centers, radii):
        # Ensure feasibility with a few Newton/scaling steps
        for _ in range(50):
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            min_dist = np.min(dist, axis=1)
            req = radii[:, None] + radii[None, :, :]
            np.fill_diagonal(req, 0)
            max_req = np.max(req, axis=1)
            
            # shrink if needed
            viol = radii + max_req - min_dist
            if np.all(viol <= 1e-12):
                break
            # Scale down radii slightly if overlapping
            over = dist < (radii[:, None] + radii[None, :, :])
            np.fill_diagonal(over, False)
            if np.any(over):
                i, j = np.where(over)
                # reduce radii of violating pairs
                scale = dist[i, j] / (radii[i] + radii[j] + 1e-12)
                radii[i] *= 0.99 * scale
                radii[j] *= 0.99 * scale
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1.0 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1.0 - centers[:, 1])
            radii = np.maximum(radii, 1e-4)
        return centers, radii

    def generate_candidates(n):
        candidates = []
        
        # 1. Hexagonal-ish grid with variable radii
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        c = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        # perturb to break symmetry
        c += np.random.uniform(-0.02, 0.02, c.shape)
        r = np.full(n, 0.5 / k)
        # Make corner/edge ones larger or smaller
        r = np.clip(np.minimum(np.minimum(c[:,0], 1-c[:,0]), np.minimum(c[:,1], 1-c[:,1])) * 0.9, 0.02, 0.2)
        candidates.append((c, r))

        # 2. Random layout with diverse sizes
        for _ in range(5):
            c = np.random.uniform(0.1, 0.9, (n, 2))
            r = np.random.uniform(0.03, 0.15, n)
            candidates.append(get_valid_packing(c, r))

        # 3. Concentric rings / cluster
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rads = np.linspace(0.1, 0.4, n)
        c = np.column_stack([0.5 + rads * np.cos(angles), 0.5 + rads * np.sin(angles)])
        c = np.clip(c, 0.1, 0.9)
        r = np.full(n, 0.05)
        candidates.append((c, r))

        return candidates

    best_centers = None
    best_radii = None
    best_score = -1.0

    candidates = generate_candidates(n)

    for c_init, r_init in candidates:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        # Flatten variables: [x_0, ..., x_{n-1}, y_0, ..., y_{n-1}, r_0, ..., r_{n-1}]
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
        for i in range(n):
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-5, 0.5)) # r

        # Constraints
        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_containment(x):
            centers_x = x[:n]
            centers_y = x[n:2*n]
            radii = x[2*n:]
            res = []
            for i in range(n):
                res.append(centers_x[i] - radii[i])
                res.append(1.0 - centers_x[i] - radii[i])
                res.append(centers_y[i] - radii[i])
                res.append(1.0 - centers_y[i] - radii[i])
            return np.array(res)

        def constraint_overlap(x):
            centers_x = x[:n]
            centers_y = x[n:2*n]
            radii = x[2*n:]
            res = []
            for i in range(n):
                for j in range(i + 1, n):
                    dist_sq = (centers_x[i] - centers_x[j])**2 + (centers_y[i] - centers_y[j])**2
                    min_dist = radii[i] + radii[j]
                    res.append(dist_sq - min_dist**2)
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_containment},
            {'type': 'ineq', 'fun': constraint_overlap}
        ]

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            if res.success or res.fun < -0.1:
                sol = res.x
                c_opt = np.column_stack([sol[:n], sol[n:2*n]])
                r_opt = sol[2*n:]
                c_opt, r_opt = get_valid_packing(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt
                    best_radii = r_opt
        except Exception:
            continue

    if best_centers is None:
        # Fallback to simple grid if optimization failed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.99)

    # Final strict validation and adjustment to guarantee strict inequality/tolerance
    best_centers, best_radii = get_valid_packing(best_centers, best_radii)
    
    # Tiny safety reduction to be 1e-9 safe
    best_radii *= 0.9999999
    best_centers, best_radii = get_valid_packing(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
