"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_packing = None
    best_score = -1.0

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        for _ in range(30):
            changed = False
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        if d < 1e-9:
                            vec = np.random.randn(2)
                            vec /= np.linalg.norm(vec) + 1e-12
                        else:
                            vec = (centers[j] - centers[i]) / d
                        excess = min_d - d
                        centers[i] -= vec * (excess / 2)
                        centers[j] += vec * (excess / 2)
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        
        # Shrink to strictly satisfy constraints
        for _ in range(50):
            valid = True
            for i in range(n):
                if radii[i] > centers[i, 0] or radii[i] > 1 - centers[i, 0] or \
                   radii[i] > centers[i, 1] or radii[i] > 1 - centers[i, 1]:
                    valid = False
                    radii[i] = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    if d < radii[i] + radii[j]:
                        valid = False
                        scale = d / (radii[i] + radii[j])
                        radii[i] *= scale * 0.999
                        radii[j] *= scale * 0.999
            if valid:
                break
        return centers, radii

    def generate_initial_layouts():
        layouts = []
        # Layout 1: Grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        c = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        rad = np.full(n, r)
        rad[0] *= 1.5
        rad[-1] *= 1.5
        layouts.append((c, rad))

        # Layout 2: Concentric/Ring + center
        c2 = []
        c2.append([0.5, 0.5])
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        for a in angles:
            c2.append([0.5 + 0.25 * np.cos(a), 0.5 + 0.25 * np.sin(a)])
        angles2 = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        for a in angles2:
            c2.append([0.5 + 0.42 * np.cos(a), 0.5 + 0.42 * np.sin(a)])
        while len(c2) < n:
            c2.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
        c2 = np.array(c2[:n])
        rad2 = np.full(n, 0.08)
        rad2[0] = 0.15
        layouts.append((c2, rad2))

        # Layout 3: Random valid
        c3 = np.random.uniform(0.2, 0.8, size=(n, 2))
        rad3 = np.full(n, 0.05)
        layouts.append((c3, rad3))

        return layouts

    layouts = generate_initial_layouts()
    
    # Add perturbed versions
    base_layouts = list(layouts)
    for c, r in base_layouts:
        for _ in range(3):
            layouts.append((c + np.random.normal(0, 0.02, size=c.shape), np.copy(r)))

    for idx, (init_c, init_r) in enumerate(layouts):
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        init_c, init_r = make_valid(init_c, init_r)
        x0 = np.hstack([init_c.flatten(), init_r])

        def objective(x):
            return -np.sum(x[2*n:])

        def constraints_func(x):
            c_pos = x[:2*n].reshape((n, 2))
            rad = x[2*n:]
            
            cons = []
            # Boundaries
            for i in range(n):
                cons.append(c_pos[i, 0] - rad[i])
                cons.append(1.0 - c_pos[i, 0] - rad[i])
                cons.append(c_pos[i, 1] - rad[i])
                cons.append(1.0 - c_pos[i, 1] - rad[i])
                cons.append(rad[i] - 0.01) # min radius

            # Pairwise distances
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(c_pos[i] - c_pos[j])
                    cons.append(d - (rad[i] + rad[j]))
            return np.array(cons)

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                constraints={'type': 'ineq', 'fun': constraints_func},
                options={'maxiter': 150, 'ftol': 1e-5}
            )
            if res.success or res.fun < -0.1:
                opt_c = res.x[:2*n].reshape((n, 2))
                opt_r = res.x[2*n:]
                opt_c, opt_r = make_valid(opt_c, opt_r)
                score = np.sum(opt_r)
                if score > best_score:
                    best_score = score
                    best_packing = (opt_c, opt_r)
        except Exception:
            continue

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r * 0.9)
        best_packing = (centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
