"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    def generate_candidate_layouts(n):
        layouts = []
        
        # Layout 1: Grid-like with varied sizes
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        centers1 = []
        radii1 = []
        for i in range(k):
            for j in range(k):
                if len(centers1) >= n:
                    break
                # Larger circles towards corners/edges
                cx = (i + 0.5) / k
                cy = (j + 0.5) / k
                dist_edge = min(cx, 1 - cx, cy, 1 - cy)
                r = r_base * (1.0 + 0.5 * (0.5 - abs(dist_edge - 0.25)))
                centers1.append([cx, cy])
                radii1.append(max(0.02, min(r, 0.2)))
        if len(centers1) == n:
            layouts.append((np.array(centers1), np.array(radii1)))

        # Layout 2: Hexagonal / staggered rows
        centers2 = []
        radii2 = []
        rows = int(np.ceil(np.sqrt(n * 1.1)))
        cols = int(np.ceil(n / rows))
        idx = 0
        for i in range(rows):
            for j in range(cols):
                if idx >= n:
                    break
                y = (i + 0.5) / rows
                x = (j + 0.5 + (0.5 if i % 2 == 1 else 0.0)) / cols
                x = min(max(x, 0.05), 0.95)
                y = min(max(y, 0.05), 0.95)
                centers2.append([x, y])
                # Larger radii in corners
                r = 0.4 / max(rows, cols)
                if (x < 0.2 or x > 0.8) and (y < 0.2 or y > 0.8):
                    r *= 1.4
                radii2.append(r)
                idx += 1
        if len(centers2) == n:
            layouts.append((np.array(centers2), np.array(radii2)))

        # Layout 3: Concentric ring + center
        centers3 = []
        radii3 = []
        centers3.append([0.5, 0.5])
        radii3.append(0.15)
        remaining = n - 1
        rings = 2
        ring_counts = [min(remaining, 8), remaining - min(remaining, 8)]
        for ring_idx, count in enumerate(ring_counts):
            if count <= 0:
                continue
            radius_ring = 0.25 + ring_idx * 0.18
            for i in range(count):
                angle = 2 * np.pi * i / count
                cx = 0.5 + radius_ring * np.cos(angle)
                cy = 0.5 + radius_ring * np.sin(angle)
                r = 0.12 if ring_idx == 0 else 0.08
                cx = np.clip(cx, r, 1 - r)
                cy = np.clip(cy, r, 1 - r)
                centers3.append([cx, cy])
                radii3.append(r)
        if len(centers3) == n:
            layouts.append((np.array(centers3), np.array(radii3)))

        return layouts

    def make_valid(centers, radii):
        n_c = len(radii)
        # Ensure inside box
        for i in range(n_c):
            centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
            centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
        
        # Iteratively push apart overlapping circles and scale down if needed
        for _ in range(15):
            changed = False
            for i in range(n_c):
                for j in range(i + 1, n_c):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        changed = True
                        if dist < 1e-8:
                            dir_vec = np.random.randn(2)
                            dir_vec /= np.linalg.norm(dir_vec)
                        else:
                            dir_vec = diff / dist
                        overlap = 0.5 * (min_dist - dist)
                        centers[i] += dir_vec * overlap
                        centers[j] -= dir_vec * overlap
            # Clip bounds
            for i in range(n_c):
                centers[i, 0] = np.clip(centers[i, 0], radii[i], 1 - radii[i])
                centers[i, 1] = np.clip(centers[i, 1], radii[i], 1 - radii[i])
            if not changed:
                break
        
        # Final fine scale down to strictly satisfy constraints
        scale = 1.0
        for _ in range(10):
            valid = True
            for i in range(n_c):
                if centers[i, 0] - radii[i] * scale < 0 or centers[i, 0] + radii[i] * scale > 1 or \
                   centers[i, 1] - radii[i] * scale < 0 or centers[i, 1] + radii[i] * scale > 1:
                    valid = False
            for i in range(n_c):
                for j in range(i + 1, n_c):
                    if np.linalg.norm(centers[i] - centers[j]) < (radii[i] + radii[j]) * scale - 1e-12:
                        valid = False
            if valid:
                break
            scale *= 0.99
        return centers, radii * scale

    def objective(x):
        # x contains: centers (2n), radii (n)
        radii_vars = x[2*n:]
        return -np.sum(radii_vars)

    def optimize_layout(centers_init, radii_init):
        x0 = np.concatenate([centers_init.flatten(), radii_init])
        
        constraints = []
        # Containment constraints
        for i in range(n):
            # x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx] - x[2*n + idx]})
            # 1 - x_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: 1 - x[2*idx] - x[2*n + idx]})
            # y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*idx+1] - x[2*n + idx]})
            # 1 - y_i - r_i >= 0
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: 1 - x[2*idx+1] - x[2*n + idx]})
            # r_i >= 0.01
            constraints.append({'type': 'ineq', 'fun': lambda x, idx=i: x[2*n + idx] - 0.01})

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                constraints.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.linalg.norm(x[2*i:2*i+2] - x[2*j:2*j+2]) - (x[2*n + i] + x[2*n + j])
                })

        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0))
            bounds.append((0.0, 1.0))
        for i in range(n):
            bounds.append((0.01, 0.5))

        res = scipy.optimize.minimize(
            objective,
            x0,
            method='SLSQP',
            constraints=constraints,
            bounds=bounds,
            options={'maxiter': 60, 'ftol': 1e-6}
        )
        
        if res.success or res.fun < 0:
            opt_x = res.x
            opt_centers = opt_x[:2*n].reshape(n, 2)
            opt_radii = opt_x[2*n:]
            return make_valid(opt_centers, opt_radii)
        else:
            return make_valid(centers_init.copy(), radii_init.copy())

    layouts = generate_candidate_layouts(n)
    if not layouts:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        layouts = [(centers, radii)]

    best_packing = None
    best_score = -1.0

    # Try optimizing each layout
    for c_init, r_init := layouts[0] if len(layouts) > 0 else (None, None): # type: ignore
        pass

    for c_init, r_init in layouts:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
        c_opt, r_opt = optimize_layout(c_init, r_init)
        score = np.sum(r_opt)
        if score > best_score:
            best_score = score
            best_packing = (c_opt, r_opt)

    # If we have time left, try perturbed versions of the best layout
    while time.perf_counter() - start_time < time_budget * 0.85 and best_packing is not None:
        c_base, r_base = best_packing
        noise_c = np.random.normal(0, 0.02, c_base.shape)
        noise_r = np.random.normal(0, 0.005, r_base.shape)
        c_pert, r_pert = make_valid(c_base + noise_c, np.clip(r_base + noise_r, 0.01, 0.5))
        c_opt, r_opt = optimize_layout(c_pert, r_pert)
        score = np.sum(r_opt)
        if score > best_score:
            best_score = score
            best_packing = (c_opt, r_opt)

    if best_packing is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.4 / k
        centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        radii = np.full(n, r)
        best_packing = make_valid(centers, radii)

    return best_packing
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
