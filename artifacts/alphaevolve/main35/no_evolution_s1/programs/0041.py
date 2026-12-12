"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
import scipy.optimize


def _ensure_valid(centers, radii, tol=1e-8):
    """Ensure all circles are strictly inside the unit square and non-overlapping."""
    n = len(centers)
    centers = np.copy(centers)
    radii = np.copy(radii)

    # Clip radii and centers to be safe
    radii = np.maximum(radii, 1e-5)
    for i in range(n):
        radii[i] = min(radii[i], centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])

    # Iterative projection to enforce boundary and distance constraints
    for _ in range(50):
        changed = False
        for i in range(n):
            r = radii[i]
            x, y = centers[i]
            nx = np.clip(x, r, 1.0 - r)
            ny = np.clip(y, r, 1.0 - r)
            if nx != x or ny != y:
                centers[i] = [nx, ny]
                changed = True

        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[j, 0] - centers[i, 0]
                dy = centers[j, 1] - centers[i, 1]
                dist = np.hypot(dx, dy)
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    if dist < 1e-9:
                        # perturb slightly
                        angle = np.random.uniform(0, 2 * np.pi)
                        centers[j] += [1e-4 * np.cos(angle), 1e-4 * np.sin(angle)]
                        continue
                    overlap = min_dist - dist
                    unit_x = dx / dist
                    unit_y = dy / dist
                    # push apart
                    shift = overlap * 0.5
                    centers[i] -= [shift * unit_x, shift * unit_y]
                    centers[j] += [shift * unit_x, shift * unit_y]
                    changed = True

        # Shrink radii slightly if needed to guarantee feasibility
        for i in range(n):
            r = radii[i]
            r = min(r, centers[i, 0], 1.0 - centers[i, 0], centers[i, 1], 1.0 - centers[i, 1])
            radii[i] = r

        for i in range(n):
            for j in range(i + 1, n):
                dist = np.hypot(centers[j, 0] - centers[i, 0], centers[j, 1] - centers[i, 1])
                if radii[i] + radii[j] > dist:
                    # proportional reduction
                    s = dist / (radii[i] + radii[j])
                    radii[i] *= s * 0.9999
                    radii[j] *= s * 0.9999

        if not changed:
            break

    # Final safe safety margin
    radii *= 0.99999
    return centers, radii


def _get_initial_layout(n):
    # Construct a mixture of larger and smaller circles
    centers = []
    radii = []

    # Place a few larger circles in corners and center
    # For n=26, we can create a nice heuristic seed
    np.random.seed(42)
    
    # Generate random points using repulsion
    pts = np.random.uniform(0.2, 0.8, size=(n, 2))
    rads = np.random.uniform(0.05, 0.12, size=n)
    
    # Or a structured layout: hexagonal-ish grid with variable sizes
    k = int(np.ceil(np.sqrt(n)))
    xs = np.linspace(0.1, 0.9, k)
    ys = np.linspace(0.1, 0.9, k)
    idx = 0
    for x in xs:
        for y in ys:
            if idx < n:
                # Vary radii based on position (larger near center or corners)
                dist_center = np.hypot(x - 0.5, y - 0.5)
                r = 0.08 + 0.04 * (1.0 - 2.0 * dist_center)
                r = np.clip(r, 0.04, 0.15)
                centers.append([x, y])
                radii.append(r)
                idx += 1
    centers = np.array(centers[:n])
    radii = np.array(radii[:n])
    return _ensure_valid(centers, radii)


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers, best_radii = _get_initial_layout(n)
    best_score = np.sum(best_radii)

    # Try multiple optimization runs with SLSQP
    max_iter = 150
    if n > 30:
        max_iter = 80

    def objective(x_vars):
        # maximize sum of radii -> minimize negative sum
        return -np.sum(x_vars[2*n:])

    # We pack variables as [x_0, y_0, ..., x_{n-1}, y_{n-1}, r_0, ..., r_{n-1}]
    def optimize_layout(init_centers, init_radii):
        x0 = np.concatenate([init_centers.flatten(), init_radii])
        
        # Bounds
        bounds = []
        for i in range(n):
            bounds.append((0.0, 1.0)) # x
            bounds.append((0.0, 1.0)) # y
        for i in range(n):
            bounds.append((1e-4, 0.5)) # r

        # Constraints
        cons = []
        
        # Boundary constraints: r_i <= x_i <= 1 - r_i, r_i <= y_i <= 1 - r_i
        for i in range(n):
            # x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i] - x[2*n + i]})
            # 1 - x_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i] - x[2*n + i]})
            # y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: x[2*i+1] - x[2*n + i]})
            # 1 - y_i - r_i >= 0
            cons.append({'type': 'ineq', 'fun': lambda x, i=i: 1.0 - x[2*i+1] - x[2*n + i]})

        # Non-overlap constraints: dist(c_i, c_j) >= r_i + r_j
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: np.hypot(x[2*i] - x[2*j], x[2*i+1] - x[2*j+1]) - (x[2*n+i] + x[2*n+j])
                })

        try:
            res = scipy.optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': max_iter, 'ftol': 1e-6}
            )
            if res.success or res.fun < -best_score:
                opt_x = res.x
                c = opt_x[:2*n].reshape(n, 2)
                r = opt_x[2*n:]
                c, r = _ensure_valid(c, r)
                return c, r
        except Exception:
            pass
        return init_centers, init_radii

    # Run optimization on initial layout
    c, r = optimize_layout(best_centers, best_radii)
    score = np.sum(r)
    if score > best_score:
        best_score = score
        best_centers, best_radii = c, r

    # Iterative restarts with perturbations while time permits
    attempt = 0
    while time.perf_counter() - start_time < time_budget * 0.75:
        attempt += 1
        np.random.seed(42 + attempt)
        # Perturb best or generate new randomized layout
        if attempt % 2 == 1:
            noise_c = np.random.normal(0, 0.05, size=best_centers.shape)
            noise_r = np.random.normal(0, 0.01, size=best_radii.shape)
            init_c, init_r = _ensure_valid(best_centers + noise_c, best_radii + noise_r)
        else:
            # Random uniform points
            init_c = np.random.uniform(0.15, 0.85, size=(n, 2))
            init_r = np.full(n, 0.05)
            init_c, init_r = _ensure_valid(init_c, init_r)

        c, r = optimize_layout(init_c, init_r)
        score = np.sum(r)
        if score > best_score:
            best_score = score
            best_centers, best_radii = c, r

    return _ensure_valid(best_centers, best_radii)
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
