"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Generate multiple diverse initial candidate layouts
    candidates = []
    
    # Candidate 1: Hexagonal-like grid with varying radii
    k = int(np.ceil(np.sqrt(n)))
    r_base = 0.5 / (k + 0.5)
    xs = np.linspace(r_base, 1 - r_base, k)
    ys = np.linspace(r_base, 1 - r_base, k)
    coords = []
    for y in ys:
        for x in xs:
            coords.append([x, y])
    centers1 = np.array(coords[:n], dtype=float)
    radii1 = np.full(n, r_base * 0.95)
    candidates.append((centers1, radii1))
    
    # Candidate 2: Corner/edge heavy configuration (larger circles near corners)
    centers2 = np.random.uniform(0.1, 0.9, size=(n, 2))
    # Place some near corners and edges
    if n >= 4:
        centers2[0] = [0.15, 0.15]
        centers2[1] = [0.85, 0.15]
        centers2[2] = [0.15, 0.85]
        centers2[3] = [0.85, 0.85]
    radii2 = np.full(n, 0.05)
    if n >= 4:
        radii2[:4] = 0.12
    candidates.append((centers2, radii2))
    
    # Candidate 3: Random jittered grid with non-uniform radii
    np.random.seed(42)
    centers3 = np.random.uniform(0.1, 0.9, size=(n, 2))
    radii3 = np.random.uniform(0.04, 0.10, size=n)
    candidates.append((centers3, radii3))

    best_valid_packing = None
    best_score = -1.0

    def pack_to_vector(centers, radii):
        return np.concatenate([centers.flatten(), radii])

    def vector_to_pack(x_vec):
        c = x_vec[:2*n].reshape((n, 2))
        r = x_vec[2*n:]
        return c, r

    # Constraints for SLSQP
    # 1. Containment: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
    # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j for i < j
    
    def constraint_func(x_vec):
        c, r = vector_to_pack(x_vec)
        cons = []
        # Containment
        for i in range(n):
            cons.append(c[i, 0] - r[i])
            cons.append(1 - r[i] - c[i, 0])
            cons.append(c[i, 1] - r[i])
            cons.append(1 - r[i] - c[i, 1])
            cons.append(r[i] - 1e-4)  # radius > 0
        
        # Non-overlap
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(c[i] - c[j])
                cons.append(dist - (r[i] + r[j]))
        return np.array(cons)

    def obj_func(x_vec):
        # maximize sum of radii -> minimize negative sum of radii
        c, r = vector_to_pack(x_vec)
        return -np.sum(r)

    # Analytic Jacobian for objective
    def obj_jac(x_vec):
        jac = np.zeros_like(x_vec)
        jac[2*n:] = -1.0
        return jac

    for centers, radii in candidates:
        if time.perf_counter() - start_time > time_budget * 0.8:
            break
            
        x0 = pack_to_vector(centers, radii)
        
        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        try:
            res = scipy.optimize.minimize(
                obj_func,
                x0,
                method='SLSQP',
                jac=obj_jac,
                constraints={'type': 'ineq', 'fun': constraint_func},
                bounds=bounds,
                options={'maxiter': 150, 'ftol': 1e-6}
            )
            
            if res.success or res.fun < 0:
                c_opt, r_opt = vector_to_pack(res.x)
                score = np.sum(r_opt)
                
                # Verify validity strictly
                valid = True
                for i in range(n):
                    if r_opt[i] <= 0 or c_opt[i, 0] < r_opt[i] - 1e-9 or c_opt[i, 0] > 1 - r_opt[i] + 1e-9:
                        valid = False
                    if c_opt[i, 1] < r_opt[i] - 1e-9 or c_opt[i, 1] > 1 - r_opt[i] + 1e-9:
                        valid = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if np.linalg.norm(c_opt[i] - c_opt[j]) < (r_opt[i] + r_opt[j]) - 1e-7:
                            valid = False
                
                if valid and score > best_score:
                    best_score = score
                    # Slightly shrink to guarantee strict validity
                    r_opt *= 0.9999
                    best_valid_packing = (c_opt.copy(), r_opt.copy())
        except Exception:
            continue

    if best_valid_packing is not None:
        return best_valid_packing

    # Fallback to initial simple grid if optimization fails
    k = int(np.ceil(np.sqrt(n)))
    r = 0.5 / (k + 1)
    centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r * 0.9)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
