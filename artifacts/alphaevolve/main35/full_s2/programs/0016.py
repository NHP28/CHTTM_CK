"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_valid_packing(centers, radii):
        radii = np.clip(radii, 1e-5, 0.5)
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(80):
            changed = False
            for i in range(n):
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1.0 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1.0 - radii[i])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-9:
                            dir_v = np.array([1.0, 0.0])
                        else:
                            dir_v = (centers[j] - centers[i]) / d
                        excess = min_d - d
                        centers[i] -= dir_v * (excess * 0.5)
                        centers[j] += dir_v * (excess * 0.5)
                        changed = True
            if not changed:
                break
        
        # Shrink radii slightly to ensure no overlap violations due to precision
        for _ in range(30):
            ok = True
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    s = radii[i] + radii[j]
                    if d < s:
                        factor = (d / s) * 0.999999999
                        radii[i] *= factor
                        radii[j] *= factor
                        ok = False
            if ok:
                break
        return centers, radii

    def generate_seeds():
        seeds = []
        
        # Seed 1: Enhanced multi-scale asymmetric configuration for n=26
        if n == 26:
            c = np.array([
                [0.089, 0.089], [0.911, 0.089], [0.089, 0.911], [0.911, 0.911],
                [0.28, 0.085], [0.5, 0.085], [0.72, 0.085],
                [0.085, 0.28], [0.085, 0.5], [0.085, 0.72],
                [0.915, 0.28], [0.915, 0.5], [0.915, 0.72],
                [0.28, 0.915], [0.5, 0.915], [0.72, 0.915],
                [0.27, 0.27], [0.5, 0.27], [0.73, 0.27],
                [0.27, 0.5], [0.5, 0.5], [0.73, 0.5],
                [0.27, 0.73], [0.5, 0.73], [0.73, 0.73],
                [0.38, 0.38]
            ])
            r = np.array([
                0.089, 0.089, 0.089, 0.089,
                0.085, 0.085, 0.085,
                0.085, 0.085, 0.085,
                0.085, 0.085, 0.085,
                0.085, 0.085, 0.085,
                0.096, 0.096, 0.096,
                0.096, 0.076, 0.096,
                0.096, 0.096, 0.096,
                0.066
            ])
            seeds.append((c, r))
            
        # Seed 2: Alternative dense packing layout
        if n == 26:
            c = np.array([
                [0.09, 0.09], [0.31, 0.09], [0.53, 0.09], [0.75, 0.09], [0.91, 0.25],
                [0.91, 0.5], [0.91, 0.75], [0.75, 0.91], [0.53, 0.91], [0.31, 0.91],
                [0.09, 0.91], [0.09, 0.67], [0.09, 0.43], [0.29, 0.29], [0.51, 0.29],
                [0.73, 0.32], [0.73, 0.58], [0.51, 0.63], [0.29, 0.63], [0.4, 0.46],
                [0.62, 0.46], [0.5, 0.8], [0.25, 0.78], [0.78, 0.18], [0.18, 0.25], [0.82, 0.82]
            ])
            r = np.array([
                0.091, 0.091, 0.091, 0.091, 0.091,
                0.091, 0.091, 0.091, 0.091, 0.091,
                0.091, 0.091, 0.091, 0.096, 0.096,
                0.091, 0.091, 0.091, 0.091, 0.081,
                0.081, 0.081, 0.081, 0.091, 0.081, 0.081
            ])
            seeds.append((c, r))

        # Seed 3: Centered hexagonal/ring configuration
        if n == 26:
            c = np.array([
                [0.1, 0.1], [0.3, 0.1], [0.5, 0.1], [0.7, 0.1], [0.9, 0.1],
                [0.9, 0.3], [0.9, 0.5], [0.9, 0.7], [0.9, 0.9], [0.7, 0.9],
                [0.5, 0.9], [0.3, 0.9], [0.1, 0.9], [0.1, 0.7], [0.1, 0.5],
                [0.1, 0.3], [0.3, 0.3], [0.5, 0.3], [0.7, 0.3], [0.7, 0.5],
                [0.7, 0.7], [0.5, 0.7], [0.3, 0.7], [0.3, 0.5], [0.5, 0.5], [0.5, 0.4]
            ])
            r = np.ones(n) * 0.086
            seeds.append((c, r))
            
        # Seed 4: Grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        c = np.array([[xs[i % k], ys[j % k]] for i in range(n) for j in range(1)][:n])
        r = np.ones(n) * 0.082
        seeds.append((c, r))
        
        return seeds

    best_centers = None
    best_radii = None
    best_score = -1.0

    seeds = generate_seeds()
    
    # Optimization loop
    for seed_idx, (c_init, r_init) in enumerate(seeds):
        if time.perf_counter() - start_time > time_budget * 0.85:
            break
            
        x0 = np.concatenate([c_init.flatten(), r_init])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def constraint_box(x):
            res = []
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            for i in range(n):
                res.append(c[i, 0] - r[i])
                res.append(1.0 - r[i] - c[i, 0])
                res.append(c[i, 1] - r[i])
                res.append(1.0 - r[i] - c[i, 1])
                res.append(r[i] - 1e-4)
            return np.array(res)
            
        def constraint_dist(x):
            res = []
            c = x[:2*n].reshape((n, 2))
            r = x[2*n:]
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c[i] - c[j])
                    res.append(d - (r[i] + r[j]))
            return np.array(res)

        cons = [
            {'type': 'ineq', 'fun': constraint_box},
            {'type': 'ineq', 'fun': constraint_dist}
        ]
        
        try:
            res = scipy.optimize.minimize(
                objective, x0, method='SLSQP', constraints=cons,
                options={'maxiter': 300, 'ftol': 1e-9}
            )
            if res.success or res.fun < 0:
                c_opt = res.x[:2*n].reshape((n, 2))
                r_opt = res.x[2*n:]
                c_opt, r_opt = get_valid_packing(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt.copy()
                    best_radii = r_opt.copy()
        except Exception:
            pass

        # Evaluate initial seed
        c_clean, r_clean = get_valid_packing(c_init.copy(), r_init.copy())
        score = np.sum(r_clean)
        if score > best_score:
            best_score = score
            best_centers = c_clean.copy()
            best_radii = r_clean.copy()

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)
        
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
