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
    best_score = -1.0
    best_centers = None
    best_radii = None

    # Multi-start loop
    while time.perf_counter() - start_time < 0.9 * time_budget:
        # Initialize centers randomly inside a safe inner region
        np.random.seed(int(time.perf_counter() * 1e6) % 2**31)
        radii = np.full(n, 0.02)
        centers = np.random.uniform(0.15, 0.85, size=(n, 2))

        # Relaxation steps
        steps = 150
        for step in range(steps):
            if time.perf_counter() - start_time > 0.95 * time_budget:
                break

            forces = np.zeros_like(centers)
            
            # Repulsion between circles
            for i in range(n):
                diff = centers[i] - centers
                dist = np.sqrt(np.sum(diff**2, axis=1))
                min_dist = radii[i] + radii + 1e-6
                overlap = min_dist - dist
                overlap[i] = 0  # ignore self
                
                mask = overlap > 0
                if np.any(mask):
                    dirs = diff / (dist[:, np.newaxis] + 1e-9)
                    forces[i] += np.sum(dirs[mask] * overlap[mask, np.newaxis], axis=0)

            # Wall repulsions
            for i in range(n):
                r = radii[i]
                x, y = centers[i]
                if x < r: forces[i, 0] += (r - x)
                if x > 1 - r: forces[i, 0] -= (x - (1 - r))
                if y < r: forces[i, 1] += (r - y)
                if y > 1 - r: forces[i, 1] -= (y - (1 - r))

            # Apply forces with damping
            damping = 0.5 * (1.0 - step / steps)
            centers += forces * damping

            # Clip to bounds
            centers[:, 0] = np.clip(centers[:, 0], radii, 1 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1 - radii)

            # Grow radii slightly
            radii *= 1.015

            # Shrink radii if overlapping
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    min_d = radii[i] + radii[j]
                    if d < min_d:
                        excess = min_d - d
                        radii[i] -= excess * 0.5
                        radii[j] -= excess * 0.5

            # Shrink radii if out of bounds
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1 - centers[:, 1])
            radii = np.maximum(radii, 1e-5)

        # Final fine-tuning growth phase
        for _ in range(50):
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(centers[i] - centers[j])
                    max_r_sum = d
                    current_r_sum = radii[i] + radii[j]
                    if max_r_sum < current_r_sum:
                        scale = max_r_sum / current_r_sum
                        radii[i] *= scale
                        radii[j] *= scale
            
            radii = np.minimum(radii, centers[:, 0])
            radii = np.minimum(radii, 1 - centers[:, 0])
            radii = np.minimum(radii, centers[:, 1])
            radii = np.minimum(radii, 1 - centers[:, 1])

        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_radii = radii.copy()

    # Safety validation & adjustment to guarantee strictly valid output
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    for i in range(n):
        best_radii[i] = min(best_radii[i], best_centers[i, 0], 1 - best_centers[i, 0], best_centers[i, 1], 1 - best_centers[i, 1])
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(best_centers[i] - best_centers[j])
            r_sum = best_radii[i] + best_radii[j]
            if d < r_sum:
                factor = (d - 1e-8) / r_sum
                if factor > 0:
                    best_radii[i] *= factor
                    best_radii[j] *= factor

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
