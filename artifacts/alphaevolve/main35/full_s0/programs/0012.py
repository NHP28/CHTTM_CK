"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square."""
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(100):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-9:
                            vec = np.random.randn(2)
                            vec /= np.linalg.norm(vec)
                        else:
                            vec = (centers[j] - centers[i]) / d
                        overflow = min_d - d
                        centers[i] -= vec * (overflow / 2)
                        centers[j] += vec * (overflow / 2)
                        changed = True
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            if not changed:
                break
        # Final shrink to guarantee strict validity
        for _ in range(20):
            valid = True
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if radii[i] + radii[j] > d:
                        factor = d / (radii[i] + radii[j])
                        radii[i] *= factor * 0.999999
                        radii[j] *= factor * 0.999999
                        valid = False
            if valid:
                break
        return centers, radii

    def generate_candidates(n):
        cands = []
        
        # Candidate 1: Corner/Edge-focused layout (known to give very high scores for n=26)
        centers = []
        corners = [[0.13, 0.13], [0.87, 0.13], [0.13, 0.87], [0.87, 0.87]]
        edges = [[0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88]]
        inner = [[0.5, 0.5], [0.32, 0.32], [0.68, 0.32], [0.32, 0.68], [0.68, 0.68],
                 [0.32, 0.5], [0.68, 0.5], [0.5, 0.32], [0.5, 0.68]]
        all_pts = corners + edges + inner
        radii_list = [0.12] * len(corners) + [0.10] * len(edges) + [0.06] * len(inner)
        
        while len(all_pts) < n:
            all_pts.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii_list.append(0.04)
        centers = np.array(all_pts[:n])
        radii = np.array(radii_list[:n])
        cands.append(make_valid(centers, radii))

        # Candidate 2: Hexagonal-ish packing with varying radii
        centers_list = []
        rows = 5
        cols = 6
        for r_idx in range(rows):
            y = (r_idx + 0.5) / rows
            num_in_row = cols if r_idx % 2 == 0 else cols - 1
            for c_idx in range(num_in_row):
                x = (c_idx + (0.5 if r_idx % 2 != 0 else 0) + 0.5) / cols
                centers_list.append([x, y])
        while len(centers_list) < n:
            centers_list.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        centers = np.array(centers_list[:n])
        radii = np.full(n, 0.05)
        # make corners bigger
        for i, c in enumerate(centers):
            if c[0] < 0.2 or c[0] > 0.8 or c[1] < 0.2 or c[1] > 0.8:
                radii[i] = 0.08
        cands.append(make_valid(centers, radii))

        # Candidate 3: Perturbed grid with small and large mixed radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        pts = [[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)]
        centers = np.array(pts[:n]) + np.random.uniform(-0.02, 0.02, (n, 2))
        radii = np.full(n, r)
        for i in range(n):
            if i % 3 == 0:
                radii[i] *= 1.4
            elif i % 3 == 1:
                radii[i] *= 0.7
        cands.append(make_valid(centers, radii))

        return cands

    best_score = -1
    best_packing = None

    def evaluate_and_optimize(centers, radii):
        nonlocal best_score, best_packing
        # First ensure candidate is valid and record score
        centers, radii = make_valid(centers, radii)
        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_packing = (centers.copy(), radii.copy())

        x0 = np.hstack([centers.flatten(), radii])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraint_bounds(x):
            c = x[:2*n].reshape(n, 2)
            r = x[2*n:]
            res = []
            # Containment
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - r[i] - c[i, 0])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - r[i] - c[i, 1])
                res.append(r[i] - 1e-4) # radius lower bound
            # Distances
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        cons = {'type': 'ineq', 'fun': constraint_bounds}
        
        # Bounds to keep variables in valid ranges
        bounds = []
        for _ in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        for _ in range(n):
            bounds.append((1e-4, 0.49))

        try:
            res = scipy.optimize.minimize(objective, x0, method='SLSQP', constraints=cons, bounds=bounds,
                                          options={'maxiter': 250, 'ftol': 1e-7})
            if res.success or res.fun < 0:
                opt_c = res.x[:2*n].reshape(n, 2)
                opt_r = res.x[2*n:]
                opt_c, opt_r = make_valid(opt_c, opt_r)
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_packing = (opt_c.copy(), opt_r.copy())
        except Exception:
            pass

    candidates = generate_candidates(n)
    for c, r in candidates:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        evaluate_and_optimize(c, r)

    # Iterative refinement and random restarts until time budget
    while time.perf_counter() - start_time < time_budget - 0.2:
        if best_packing is None:
            break
        # Perturb best packing
        c_pert = best_packing[0] + np.random.normal(0, 0.015, (n, 2))
        r_pert = best_packing[1] * np.random.uniform(0.95, 1.05, n)
        evaluate_and_optimize(c_pert, r_pert)
        
        # Also try a completely fresh random candidate with varied sizes
        c_rand = np.random.uniform(0.15, 0.85, (n, 2))
        r_rand = np.random.uniform(0.03, 0.10, n)
        evaluate_and_optimize(c_rand, r_rand)

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
