"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np

def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()
    
    # Generate multiple initial configurations (hexagonal, grid, random) and relax them
    best_centers = None
    best_radii = None
    best_score = -1.0

    # Helper to initialize different seed layouts
    def get_initial_layout(seed):
        rng = np.random.default_rng(seed)
        # Try hexagonal-like or jittered grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.45 / k
        centers = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    x = (i + 0.5 + rng.uniform(-0.15, 0.15)) / k
                    y = (j + 0.5 + rng.uniform(-0.15, 0.15)) / k
                    centers.append([np.clip(x, r, 1-r), np.clip(y, r, 1-r)])
        centers = np.array(centers[:n])
        radii = np.full(n, r * 0.8)
        return centers, radii

    num_attempts = 15
    for attempt in range(num_attempts):
        if time.perf_counter() - start_time > 0.85 * time_budget:
            break

        centers, radii = get_initial_layout(42 + attempt * 17)
        
        # Physics simulation: push overlapping circles apart, grow radii, bounce off walls
        steps = 150
        dt = 0.02
        for step in range(steps):
            if time.perf_counter() - start_time > 0.9 * time_budget:
                break
                
            # Grow radii slightly if possible
            radii *= 1.01
            
            # Forces
            fx = np.zeros(n)
            fy = np.zeros(n)
            
            # Wall forces
            for i in range(n):
                ri = radii[i]
                xi, yi = centers[i]
                if xi - ri < 0:
                    fx[i] += (ri - xi) * 10.0
                    xi = ri
                elif xi + ri > 1:
                    fx[i] += (1 - ri - xi) * 10.0
                    xi = 1 - ri
                if yi - ri < 0:
                    fy[i] += (ri - yi) * 10.0
                    yi = ri
                elif yi + ri > 1:
                    fy[i] += (1 - ri - yi) * 10.0
                    yi = 1 - ri

            # Pairwise overlap forces
            for i in range(n):
                for j in range(i + 1, n):
                    dx = centers[j, 0] - centers[i, 0]
                    dy = centers[j, 1] - centers[i, 1]
                    dist = np.hypot(dx, dy)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        overlap = min_dist - dist
                        if dist > 1e-6:
                            nx = dx / dist
                            ny = dy / dist
                        else:
                            nx, ny = 1.0, 0.0
                        # Push apart
                        force = overlap * 15.0
                        fx[i] -= nx * force
                        fy[i] -= ny * force
                        fx[j] += nx * force
                        fy[j] += ny * force
                        # Shrink slightly to resolve severe overlap
                        radii[i] *= 0.995
                        radii[j] *= 0.995

            # Update positions with damping
            centers[:, 0] += fx * dt
            centers[:, 1] += fy * dt
            
            # Clamp inside box
            for i in range(n):
                ri = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], ri, 1 - ri)
                centers[i, 1] = np.clip(centers[i, 1], ri, 1 - ri)

        # Final local optimization or refinement for this attempt
        score = np.sum(radii)
        if score > best_score:
            # Validate
            valid = True
            for i in range(n):
                ri = radii[i]
                xi, yi = centers[i]
                if ri <= 0 or xi < ri - 1e-9 or xi > 1 - ri + 1e-9 or yi < ri - 1e-9 or yi > 1 - ri + 1e-9:
                    valid = False
                    break
                for j in range(i + 1, n):
                    if np.hypot(xi - centers[j, 0], yi - centers[j, 1]) < ri + radii[j] - 1e-7:
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                best_score = score
                best_centers = centers.copy()
                best_radii = radii.copy()

    if best_centers is None:
        # Fallback to simple grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k * 0.95
        best_centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    # Safety shrink to strictly satisfy tolerance
    best_radii = np.maximum(1e-6, best_radii - 1e-7)
    for i in range(n):
        xi, yi = best_centers[i]
        ri = best_radii[i]
        best_centers[i, 0] = np.clip(xi, ri, 1 - ri)
        best_centers[i, 1] = np.clip(yi, ri, 1 - ri)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
