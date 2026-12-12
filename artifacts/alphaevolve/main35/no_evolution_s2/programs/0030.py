"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(20):
            changed = False
            for i in range(n):
                # Bounds
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        if d > 1e-12:
                            overlap = (radii[i] + radii[j] - d) / 2.0
                            dir_vec = (centers[j] - centers[i]) / d
                            centers[i] -= dir_vec * overlap * 0.5
                            centers[j] += dir_vec * overlap * 0.5
                            radii[i] = max(1e-5, radii[i] - overlap * 0.5)
                            radii[j] = max(1e-5, radii[j] - overlap * 0.5)
                            changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        
        # Final shrink for absolute safety
        for _ in range(5):
            for i in range(n):
                radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        scale = d / (radii[i] + radii[j])
                        radii[i] *= scale * 0.99999
                        radii[j] *= scale * 0.99999
        return centers, radii

    def get_initial_guesses():
        guesses = []
        
        # 1. Perturbed grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        c = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r)
        guesses.append((c.copy(), rad.copy()))
        
        # 2. Hexagonal / staggered rows
        c_hex = []
        row = 0
        y = 0.1
        while len(c_hex) < n:
            x_step = 0.2
            x = 0.1 + (0.1 * (row % 2))
            while x <= 0.9 and len(c_hex) < n:
                c_hex.append([x, y])
                x += x_step
            y += 0.1732
            row += 1
        c_hex = np.array(c_hex[:n])
        rad_hex = np.full(n, 0.05)
        guesses.append((c_hex, rad_hex))

        # 3. Corner / Edge biased layout
        c_rand = np.random.uniform(0.15, 0.85, size=(n, 2))
        # Place some near corners
        if n >= 4:
            c_rand[0] = [0.1, 0.1]
            c_rand[1] = [0.9, 0.1]
            c_rand[2] = [0.1, 0.9]
            c_rand[3] = [0.9, 0.9]
        rad_rand = np.full(n, 0.05)
        guesses.append((c_rand, rad_rand))
        
        return guesses

    best_score = -1.0
    best_packing = None

    # SLSQP Optimization setup
    def objective(x):
        return -np.sum(x[2*n:])

    def constraints_func(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        cons = []
        # Boundary constraints: r <= cx <= 1-r, r <= cy <= 1-r
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 0])
            cons.append(centers[i, 1] - radii[i])
            cons.append(1.0 - radii[i] - centers[i, 1])
            cons.append(radii[i] - 1e-5) # radius > 0

        # Non-overlap constraints: dist >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))
                
        return np.array(cons)

    guesses = get_initial_guesses()
    
    for centers_init, radii_init in guesses:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        centers_init, radii_init = make_valid(centers_init, radii_init)
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        # Bounds: centers in [0, 1], radii in [1e-5, 0.5]
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n
        
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                opt_centers = res.x[:2*n].reshape((n, 2))
                opt_radii = res.x[2*n:]
                opt_centers, opt_radii = make_valid(opt_centers, opt_radii)
                score = np.sum(opt_radii)
                if score > best_score:
                    best_score = score
                    best_packing = (opt_centers.copy(), opt_radii.copy())
        except Exception:
            pass

    # Fallback to best initial if optimization failed
    if best_packing is None:
        c, r = get_initial_guesses()[0]
        best_packing = make_valid(c, r)

    # Time-budget aware random restart loop
    while time.perf_counter() - start_time < time_budget * 0.95:
        c_rand = np.random.uniform(0.1, 0.9, size=(n, 2))
        r_rand = np.random.uniform(0.02, 0.1, size=(n,))
        c_rand, r_rand = make_valid(c_rand, r_rand)
        
        x0 = np.concatenate([c_rand.flatten(), r_rand])
        bounds = [(0.0, 1.0)] * (2 * n) + [(1e-5, 0.5)] * n
        
        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                bounds=bounds,
                options={'maxiter': 80, 'ftol': 1e-5}
            )
            opt_centers = res.x[:2*n].reshape((n, 2))
            opt_radii = res.x[2*n:]
            opt_centers, opt_radii = make_valid(opt_centers, opt_radii)
            score = np.sum(opt_radii)
            if score > best_score:
                best_score = score
                best_packing = (opt_centers.copy(), opt_radii.copy())
        except Exception:
            break

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
