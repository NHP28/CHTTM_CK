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
        for _ in range(80):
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
                        radii[i] *= factor * 0.9999999
                        radii[j] *= factor * 0.9999999
                        valid = False
            if valid:
                break
        return centers, radii

    def generate_candidates(n):
        cands = []
        
        # Candidate 1: perturbed grid with varying radii
        k = int(np.ceil(np.sqrt(n)))
        pts = [[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)]
        centers = np.array(pts[:n]) + np.random.uniform(-0.015, 0.015, (n, 2))
        radii = np.full(n, 0.45 / k)
        cands.append(make_valid(centers, radii))

        # Candidate 2: Hexagonal-ish packing
        centers_list = []
        rows = int(np.ceil(np.sqrt(n)))
        y = 0.08
        idx = 0
        while idx < n:
            row_n = min(rows, n - idx)
            x_step = 0.84 / max(1, row_n - 1) if row_n > 1 else 0.84
            for i in range(row_n):
                centers_list.append([0.08 + i * x_step + (0.04 if (idx // rows) % 2 == 1 else 0), y])
                idx += 1
            y += 0.84 / max(1, rows - 1)
        centers = np.array(centers_list[:n])
        radii = np.full(n, 0.38 / rows)
        cands.append(make_valid(centers, radii))

        # Candidate 3: Larger corners and edges, smaller interior
        centers = []
        corners = [[0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88],
                   [0.5, 0.1], [0.5, 0.9], [0.1, 0.5], [0.9, 0.5],
                   [0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7]]
        radii_list = [0.11 if i < 4 else (0.08 if i < 8 else 0.06) for i in range(len(corners))]
        for c in corners:
            centers.append(c)
        while len(centers) < n:
            centers.append([np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)])
            radii_list.append(0.045)
        cands.append(make_valid(np.array(centers), np.array(radii_list[:n])))

        # Candidate 4: Concentric ring layout
        centers_ring = []
        radii_ring = []
        centers_ring.append([0.5, 0.5])
        radii_ring.append(0.12)
        rem = n - 1
        r_ring = 0.35
        for i in range(rem):
            angle = 2 * np.pi * i / rem
            centers_ring.append([0.5 + r_ring * np.cos(angle), 0.5 + r_ring * np.sin(angle)])
            radii_ring.append(0.08)
        cands.append(make_valid(np.array(centers_ring), np.array(radii_ring)))

        return cands

    best_score = -1
    best_packing = None

    def evaluate_and_optimize(centers, radii):
        nonlocal best_score, best_packing
        score_init = np.sum(radii)
        if score_init > best_score:
            best_score = score_init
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
                res.append(r[i] - 1e-4)
            # Distances
            for i in range(n):
                for j in range(i + 1, n):
                    dist = np.linalg.norm(c[i] - c[j])
                    res.append(dist - (r[i] + r[j]))
            return np.array(res)

        cons = {'type': 'ineq', 'fun': constraint_bounds}
        
        try:
            res = scipy.optimize.minimize(objective, x0, method='SLSQP', constraints=cons, 
                                          options={'maxiter': 150, 'ftol': 1e-5})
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
        evaluate_and_optimize(c, r)

    # Iterative refinement and random restarts until time budget
    while time.perf_counter() - start_time < time_budget - 0.2:
        if best_packing is None:
            break
        # Perturb best packing
        c_pert = best_packing[0] + np.random.normal(0, 0.03, (n, 2))
        r_pert = best_packing[1] * np.random.uniform(0.85, 1.15, n)
        c_pert, r_pert = make_valid(c_pert, r_pert)
        evaluate_and_optimize(c_pert, r_pert)
        
        # Fresh random candidate
        c_rand = np.random.uniform(0.15, 0.85, (n, 2))
        r_rand = np.full(n, 0.05)
        c_rand, r_rand = make_valid(c_rand, r_rand)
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
