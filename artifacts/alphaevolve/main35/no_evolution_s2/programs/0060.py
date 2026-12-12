"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def get_initial_layouts(n):
        layouts = []
        # Layout 1: Hexagonal-like grid with varying sizes (larger corners/edges, smaller center)
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        c = []
        for x in xs:
            for y in ys:
                c.append([x, y])
        c = np.array(c[:n])
        # initial radii based on distance to center
        r = np.array([0.15 - 0.08 * np.sqrt((x-0.5)**2 + (y-0.5)**2) for x, y in c])
        r = np.clip(r, 0.03, 0.25)
        layouts.append((c, r))
        
        # Layout 2: Concentric circles / ring structure
        c = []
        r = []
        c.append([0.5, 0.5])
        r.append(0.12)
        rem = n - 1
        ring_idx = 1
        while len(c) < n:
            num_in_ring = min(rem, 6 * ring_idx)
            angles = np.linspace(0, 2 * np.pi, num_in_ring, endpoint=False)
            dist = 0.15 * ring_idx
            for angle in angles:
                if len(c) >= n: break
                x = 0.5 + dist * np.cos(angle)
                y = 0.5 + dist * np.sin(angle)
                c.append([x, y])
                r.append(max(0.03, 0.15 - 0.03 * ring_idx))
            rem = n - len(c)
            ring_idx += 1
        layouts.append((np.array(c), np.array(r)))
        
        # Layout 3: Random valid initial configuration
        np.random.seed(42)
        c = np.random.uniform(0.2, 0.8, (n, 2))
        r = np.full(n, 0.05)
        layouts.append((c, r))
        
        return layouts

    def pack_loss(x):
        # x contains [c_0_x, c_0_y, ..., c_{n-1}_x, c_{n-1}_y, r_0, ..., r_{n-1}]
        radii = x[2*n:]
        return -np.sum(radii)

    def pack_constraints(x):
        centers = x[:2*n].reshape((n, 2))
        radii = x[2*n:]
        
        # Constraint list:
        # 1. Containment: r_i <= c_i,x <= 1 - r_i and r_i <= c_i,y <= 1 - r_i
        # 2. Non-overlap: dist(c_i, c_j) >= r_i + r_j
        
        cons = []
        # Containment
        for i in range(n):
            cons.append(centers[i, 0] - radii[i])            # >= 0
            cons.append(1.0 - radii[i] - centers[i, 0])      # >= 0
            cons.append(centers[i, 1] - radii[i])            # >= 0
            cons.append(1.0 - radii[i] - centers[i, 1])      # >= 0
            cons.append(radii[i] - 1e-4)                     # >= 0
            
        # Non-overlap
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                cons.append(dist - (radii[i] + radii[j]))    # >= 0
                
        return np.array(cons)

    best_centers = None
    best_radii = None
    best_score = -1.0

    layouts = get_initial_layouts(n)
    
    # Try optimization on each layout, repeat with perturbations if time permits
    iter_count = 0
    while time.perf_counter() - start_time < time_budget * 0.85:
        for base_c, base_r in layouts:
            if time.perf_counter() - start_time >= time_budget * 0.85:
                break
                
            # Add small random perturbation if iter_count > 0
            if iter_count > 0:
                base_c = base_c + np.random.normal(0, 0.02, base_c.shape)
                base_c = np.clip(base_c, 0.1, 0.9)
                base_r = base_r * np.random.uniform(0.9, 1.1, base_r.shape)
                base_r = np.clip(base_r, 0.02, 0.25)

            x0 = np.concatenate([base_c.flatten(), base_r])
            
            # Bounds
            bounds = []
            for i in range(n):
                bounds.append((0.0, 1.0)) # x
                bounds.append((0.0, 1.0)) # y
            for i in range(n):
                bounds.append((1e-4, 0.5)) # r

            try:
                res = scipy.optimize.minimize(
                    pack_loss,
                    x0,
                    method='SLSQP',
                    constraints={'type': 'ineq', 'fun': pack_constraints},
                    bounds=bounds,
                    options={'maxiter': 150, 'ftol': 1e-6}
                )
                
                if res.success or res.fun < 0:
                    c_cand = res.x[:2*n].reshape((n, 2))
                    r_cand = res.x[2*n:]
                    
                    # Verify validity and score strictly
                    score = np.sum(r_cand)
                    if score > best_score:
                        # Check strict validity
                        valid = True
                        for i in range(n):
                            if not (r_cand[i] <= c_cand[i, 0] <= 1 - r_cand[i] and 
                                    r_cand[i] <= c_cand[i, 1] <= 1 - r_cand[i]):
                                valid = False
                                break
                        for i in range(n):
                            for j in range(i + 1, n):
                                if np.linalg.norm(c_cand[i] - c_cand[j]) < (r_cand[i] + r_cand[j]) - 1e-7:
                                    valid = False
                                    break
                            if not valid: break
                            
                        if valid:
                            best_score = score
                            best_centers = c_cand.copy()
                            best_radii = r_cand.copy()
            except Exception:
                pass
                
        iter_count += 1
        if iter_count > 5:
            break

    if best_centers is None:
        # Fallback to simple grid if optimization failed
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.9
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Final safe shrinkage to guarantee 100% validity against tolerance
    for _ in range(3):
        for i in range(n):
            best_radii[i] = min(best_radii[i], best_centers[i, 0], 1.0 - best_centers[i, 0], 
                                best_centers[i, 1], 1.0 - best_centers[i, 1])
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(best_centers[i] - best_centers[j])
                rad_sum = best_radii[i] + best_radii[j]
                if dist < rad_sum:
                    excess = rad_sum - dist
                    best_radii[i] -= excess / 2.0
                    best_radii[j] -= excess / 2.0

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
