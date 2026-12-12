"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np


def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Initialize with a standard grid packing as a safe fallback
    k = int(np.ceil(np.sqrt(n)))
    r_init = 0.5 / (k + 1)
    # Start with some small random or grid positions
    np.random.seed(42)
    
    # Try multiple random restarts of circle packing optimization within time budget
    best_centers = None
    best_radii = None
    best_score = -1.0

    # We can use gradient-free optimization or physics-based relaxation
    while time.perf_counter() - start_time < time_budget * 0.8:
        # Generate random initial positions inside a safe margin
        margin = 0.1
        centers = np.random.uniform(margin, 1.0 - margin, size=(n, 2))
        
        # Start with small radii
        radii = np.full(n, 0.02)
        
        # Iterative growth and repulsion (physics-like relaxation)
        for step in range(150):
            if time.perf_counter() - start_time > time_budget * 0.9:
                break
                
            # Grow all radii slightly
            radii += 0.002
            
            # Ensure boundaries
            radii = np.maximum(radii, 0.001)
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            
            # Resolve overlaps and push towards growth
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(dist, np.inf)
            
            min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
            overlap = min_dist - dist
            
            # If there's overlap, push circles apart
            has_overlap = overlap > 0
            if np.any(has_overlap):
                # Push apart
                for i in range(n):
                    for j in range(i + 1, n):
                        d = dist[i, j]
                        min_d = radii[i] + radii[j]
                        if d < min_d:
                            if d < 1e-6:
                                direction = np.random.randn(2)
                                direction /= np.linalg.norm(direction)
                            else:
                                direction = diff[i, j] / d
                            push = (min_d - d) * 0.5
                            centers[i] += direction * push
                            centers[j] -= direction * push
                            
            # Re-enforce boundaries
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            
        # Refine radii as much as possible without overlap
        for _ in range(50):
            diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(dist, np.inf)
            
            # Max possible radius for each circle restricted by neighbors and walls
            wall_dist = np.minimum(
                np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
                np.minimum(centers[:, 1], 1.0 - centers[:, 1])
            )
            
            # neighbor constraints: dist[i,j] >= r[i] + r[j] => r[i] <= dist[i,j] - r[j]
            # We can iteratively solve for maximum radii
            for _sub in range(10):
                new_radii = wall_dist.copy()
                for i in range(n):
                    allowed_by_neighbors = dist[i, :] - radii
                    new_radii[i] = min(new_radii[i], np.min(allowed_by_neighbors))
                radii = np.maximum(0.001, np.minimum(radii, new_radii))

        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_radii = radii.copy()
            
        # If we only have 1 iteration, break to save time if needed, but time_budget allows more
        break

    if best_centers is None:
        # Fallback to grid
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
