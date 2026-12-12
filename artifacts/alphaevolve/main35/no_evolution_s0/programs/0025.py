"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(30):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        if d < 1e-12:
                            dir_vec = np.array([1.0, 0.0])
                        else:
                            dir_vec = (centers[j] - centers[i]) / d
                        excess = s - d
                        centers[i] -= dir_vec * (excess / 2)
                        centers[j] += dir_vec * (excess / 2)
                        changed = True
                centers[i] = np.clip(centers[i], radii[i], 1.0 - radii[i])
            if not changed:
                break
        for i in range(n):
            r_max = min(centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            radii[i] = min(radii[i], r_max)
        for _ in range(50):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        factor = d / s
                        radii[i] *= factor * 0.999999
                        radii[j] *= factor * 0.999999
                        changed = True
            if not changed:
                break
        for i in range(n):
            r_max = min(centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            radii[i] = min(radii[i], r_max)
        return centers, radii

    def generate_candidates():
        cands = []
        # 1. Perturbed grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        centers = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    centers.append([(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k])
        centers = np.array(centers[:n])
        radii = np.full(n, r)
        cands.append(make_valid(centers, radii))
        
        # 2. Hexagonal / staggered
        centers = []
        radii = []
        row = 0
        y = 0.1
        while len(centers) < n:
            x_step = 0.2
            x = 0.1 + (row % 2) * 0.1
            while x <= 0.9 and len(centers) < n:
                centers.append([x, y])
                radii.append(0.08)
                x += x_step
            y += 0.1732
            row += 1
        cands.append(make_valid(np.array(centers), np.array(radii)))
        
        # 3. Random mixture of sizes
        np.random.seed(42)
        centers = np.random.uniform(0.2, 0.8, size=(n, 2))
        radii = np.random.uniform(0.03, 0.12, size=n)
        cands.append(make_valid(centers, radii))
        
        return cands

    best_centers = None
    best_radii = None
    best_score = -1.0

    candidates = generate_candidates()
    
    for init_c, init_r in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
        
        # Set up SLSQP optimization
        x0 = np.concatenate([init_c.flatten(), init_r])
        
        def objective(x):
            return -np.sum(x[2 * n:])
        
        def constraints_func(x):
            c = x[:2 * n].reshape((n, 2))
            r = x[2 * n:]
            cons = []
            # Containment constraints
            for i in range(n):
                cons.append(c[i, 0] - r[i])
                cons.append(1.0 - r[i] - c[i, 0])
                cons.append(c[i, 1] - r[i])
                cons.append(1.0 - r[i] - c[i, 1])
                cons.append(r[i] - 1e-4)
            # Non-overlap constraints
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    cons.append(d - (r[i] + r[j]))
            return np.array(cons)
            
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        for i in range(n):
            bounds.append((1e-4, 0.5))
            
        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            if res.success or res.fun < 0:
                opt_c = res.x[:2 * n].reshape((n, 2))
                opt_r = res.x[2 * n:]
                opt_c, opt_r = make_valid(opt_c, opt_r)
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_centers = opt_c
                    best_radii = opt_r
        except Exception:
            pass

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        best_centers, best_radii = make_valid(best_centers, best_radii)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
