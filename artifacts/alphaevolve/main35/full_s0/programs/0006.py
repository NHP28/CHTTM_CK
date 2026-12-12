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
                        radii[i] *= factor * 0.9999999
                        radii[j] *= factor * 0.9999999
                        valid = False
            if valid:
                break
        return centers, radii

    def generate_candidates(n):
        cands = []
        
        # Candidate 1: Corner-heavy layout + center fill
        centers = []
        radii_list = []
        # 4 corners get larger circles
        r_corner = 0.16
        corner_pts = [[r_corner, r_corner], [1-r_corner, r_corner], [r_corner, 1-r_corner], [1-r_corner, 1-r_corner]]
        for c in corner_pts:
            centers.append(c)
            radii_list.append(r_corner)
        
        # Edge midpoints
        r_edge = 0.12
        edge_pts = [[0.5, r_edge], [0.5, 1-r_edge], [r_edge, 0.5], [1-r_edge, 0.5]]
        for c in edge_pts:
            centers.append(c)
            radii_list.append(r_edge)

        # Remaining circles in a grid/spiral in the middle
        rem = n - len(centers)
        k = int(np.ceil(np.sqrt(rem)))
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    x = 0.3 + 0.4 * (i + 0.5) / k
                    y = 0.3 + 0.4 * (j + 0.5) / k
                    centers.append([x, y])
                    radii_list.append(0.08)
        cands.append(make_valid(np.array(centers[:n]), np.array(radii_list[:n])))

        # Candidate 2: Hexagonal packed rows with variable sizes
        centers_list = []
        radii_list = []
        rows = 5
        y = 0.1
        idx = 0
        while idx < n and rows > 0:
            row_n = min(6, n - idx)
            x_step = 0.8 / max(1, row_n - 1) if row_n > 1 else 0.8
            offset = 0.04 if (idx % 2 == 1) else 0.0
            for i in range(row_n):
                cx = np.clip(0.1 + i * x_step + offset, 0.08, 0.92)
                cy = np.clip(y, 0.08, 0.92)
                centers_list.append([cx, cy])
                radii_list.append(0.085 if (i == 0 or i == row_n - 1) else 0.075)
                idx += 1
            y += 0.18
        cands.append(make_valid(np.array(centers_list[:n]), np.array(radii_list[:n])))

        # Candidate 3: Perturbed hexagonal lattice
        k = int(np.ceil(np.sqrt(n)))
        pts = []
        rads = []
        for i in range(k):
            for j in range(k):
                x = (i + 0.5 + (0.5 if j % 2 == 1 else 0)) / (k + 0.5)
                y = (j + 0.5) / (k + 0.5)
                if 0.05 <= x <= 0.95 and 0.05 <= y <= 0.95:
                    pts.append([x, y])
                    rads.append(0.4 / k)
        centers = np.array(pts[:n])
        radii = np.array(rads[:n])
        cands.append(make_valid(centers, radii))

        return cands

    best_score = -1
    best_packing = None

    def evaluate_and_optimize(centers, radii):
        nonlocal best_score, best_packing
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
                res.append(r[i] - 0.02) # radius lower bound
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
        c_pert = best_packing[0] + np.random.normal(0, 0.015, (n, 2))
        r_pert = best_packing[1] * np.random.uniform(0.95, 1.05, n)
        c_pert, r_pert = make_valid(c_pert, r_pert)
        evaluate_and_optimize(c_pert, r_pert)
        
        # Also try a fresh candidate from generate_candidates
        new_cands = generate_candidates(n)
        if new_cands:
            nc, nr = new_cands[np.random.choice(len(new_cands))]
            evaluate_and_optimize(nc + np.random.normal(0, 0.01, (n, 2)), nr)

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
