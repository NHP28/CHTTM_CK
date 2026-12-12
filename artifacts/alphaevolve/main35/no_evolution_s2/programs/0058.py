"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_seeds(n):
        seeds = []
        
        # Seed 1: Corner-heavy / mixed sizes
        # 4 corners, some edges, some interior
        centers = []
        radii = []
        
        # Let's generate a few distinct structured layouts
        # Layout A: Hexagonal-ish lattice with variable sizes
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        xs = np.linspace(0.1, 0.9, cols)
        ys = np.linspace(0.1, 0.9, rows)
        grid_centers = []
        for y in ys:
            for x in xs:
                grid_centers.append([x, y])
        grid_centers = np.array(grid_centers[:n])
        
        # Perturb and assign varying sizes
        np.random.seed(42)
        c_a = grid_centers + np.random.uniform(-0.02, 0.02, grid_centers.shape)
        c_a = np.clip(c_a, 0.1, 0.9)
        r_a = np.ones(n) * 0.08
        seeds.append((c_a, r_a))
        
        # Layout B: Larger radii in corners and center, smaller elsewhere
        c_b = np.random.uniform(0.15, 0.85, (n, 2))
        r_b = np.random.uniform(0.04, 0.1, n)
        seeds.append((c_b, r_b))

        # Layout C: Circle packing spiral / concentric
        angles = np.linspace(0, 4 * np.pi, n, endpoint=False)
        radii_sp = np.linspace(0.05, 0.4, n)
        xs = 0.5 + radii_sp * np.cos(angles) * 0.8
        ys = 0.5 + radii_sp * np.sin(angles) * 0.8
        c_c = np.clip(np.stack([xs, ys], axis=-1), 0.1, 0.9)
        r_c = np.ones(n) * 0.06
        seeds.append((c_c, r_c))
        
        return seeds

    def make_valid(centers, radii):
        centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
        # Shrink radii if needed and resolve overlaps iteratively
        for _ in range(50):
            changed = False
            for i in range(n):
                # Bounds check
                radii[i] = min(radii[i], centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
                if radii[i] < 1e-5:
                    radii[i] = 1e-5
            
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    req = radii[i] + radii[j]
                    if d < req:
                        if d < 1e-8:
                            centers[j] += np.random.uniform(-1e-4, 1e-4, 2)
                            d = np.linalg.norm(centers[i] - centers[j])
                        factor = req / (d + 1e-12)
                        # Push apart slightly and reduce radii
                        excess = req - d
                        radii[i] = max(1e-5, radii[i] - excess * 0.5)
                        radii[j] = max(1e-5, radii[j] - excess * 0.5)
                        changed = True
            centers = np.clip(centers, radii[:, None], 1.0 - radii[:, None])
            if not changed:
                break
        return centers, radii

    best_centers = None
    best_radii = None
    best_score = -1.0

    seeds = get_initial_seeds(n)
    
    # Add random restarts if time permits
    while time.perf_counter() - start_time < time_budget * 0.85:
        if len(seeds) > 0:
            c_init, r_init = seeds.pop(0)
        else:
            c_init = np.random.uniform(0.1, 0.9, (n, 2))
            r_init = np.random.uniform(0.03, 0.1, n)
            
        c_init, r_init = make_valid(c_init, r_init)
        
        # Optimization variables: x (n), y (n), r (n) -> 3n
        x0 = np.concatenate([c_init[:, 0], c_init[:, 1], r_init])
        
        def objective(x):
            return -np.sum(x[2*n:])
            
        def obj_grad(x):
            grad = np.zeros(3 * n)
            grad[2*n:] = -1.0
            return grad

        constraints = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i and r_i <= y_i <= 1 - r_i
        # i.e., x_i - r_i >= 0, 1 - r_i - x_i >= 0
        for i in range(n):
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[i] - x[2*n + i]})
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*n + i] - x[i]})
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[n + i] - x[2*n + i]})
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*n + i] - x[n + i]})
            constraints.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*n + i] - 1e-5}) # min radius

        # Distance constraints between all pairs
        pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pair_indices:
            constraints.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: (x[i] - x[j])**2 + (x[n + i] - x[n + j])**2 - (x[2*n + i] + x[2*n + j])**2
            })

        time_left = time_budget - (time.perf_counter() - start_time)
        maxiter = 100 if time_left > 3.0 else 30

        try:
            res = minimize(
                objective,
                x0,
                method='SLSQP',
                jac=obj_grad,
                constraints=constraints,
                options={'maxiter': maxiter, 'ftol': 1e-6}
            )
            
            if res.success or res.nit > 0:
                c_opt = np.stack([res.x[:n], res.x[n:2*n]], axis=-1)
                r_opt = res.x[2*n:]
                c_opt, r_opt = make_valid(c_opt, r_opt)
                score = np.sum(r_opt)
                if score > best_score:
                    best_score = score
                    best_centers = c_opt.copy()
                    best_radii = r_opt.copy()
        except Exception:
            pass

        if len(seeds) == 0 and time.perf_counter() - start_time < time_budget * 0.7:
            # Generate more random perturbed starts around best so far
            if best_centers is not None:
                seeds.append((best_centers + np.random.normal(0, 0.02, best_centers.shape), best_radii * np.random.uniform(0.9, 1.1, n)))
            else:
                seeds.append((np.random.uniform(0.1, 0.9, (n, 2)), np.ones(n) * 0.05))

    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return make_valid(best_centers, best_radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
