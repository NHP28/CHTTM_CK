"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    best_centers = None
    best_radii = None
    best_score = -1.0

    np.random.seed(42)
    seeds_to_try = [42, 123, 999, 2024]
    
    for seed in seeds_to_try:
        if time.perf_counter() - start_time > time_budget * 0.7:
            break
            
        rng = np.random.default_rng(seed)
        
        # Initialize with variable radii to allow size hierarchy (some large, some small)
        radii = rng.uniform(0.03, 0.08, size=n)
        centers = rng.uniform(0.15, 0.85, size=(n, 2))
        
        # Physics relaxation loop
        steps = int(min(time_budget * 150, 600))
        for step in range(steps):
            if time.perf_counter() - start_time > time_budget * 0.85:
                break
                
            fx = np.zeros(n)
            fy = np.zeros(n)
            
            # Boundary forces
            for i in range(n):
                r = radii[i]
                x, y = centers[i]
                if x < r: fx[i] += (r - x) * 2.0
                if x > 1 - r: fx[i] -= (x - (1 - r)) * 2.0
                if y < r: fy[i] += (r - y) * 2.0
                if y > 1 - r: fy[i] -= (y - (1 - r)) * 2.0
                
            # Pairwise forces with distance weighting
            for i in range(n):
                for j in range(i + 1, n):
                    diff = centers[i] - centers[j]
                    dist = np.linalg.norm(diff)
                    min_dist = radii[i] + radii[j]
                    if dist < min_dist:
                        overlap = min_dist - dist
                        if dist > 1e-6:
                            direction = diff / dist
                        else:
                            direction = rng.normal(size=2)
                            direction /= np.linalg.norm(direction)
                        fx[i] += direction[0] * overlap * 0.5
                        fy[i] += direction[1] * overlap * 0.5
                        fx[j] -= direction[0] * overlap * 0.5
                        fy[j] -= direction[1] * overlap * 0.5
                        
            centers[:, 0] += fx * 0.4
            centers[:, 1] += fy * 0.4
            
            # Grow radii slightly, larger growth for smaller circles to balance
            radii *= 1.002
            
            # Clip centers to valid bounds
            for i in range(n):
                r = radii[i]
                centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
                centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)

        # Ensure strict validity and calculate score
        for i in range(n):
            r = radii[i]
            centers[i, 0] = np.clip(centers[i, 0], r + 1e-8, 1 - r - 1e-8)
            centers[i, 1] = np.clip(centers[i, 1], r + 1e-8, 1 - r - 1e-8)

        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    factor = (dist / min_dist) * 0.9999
                    radii[i] *= factor
                    radii[j] *= factor

        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_radii = radii.copy()

    # Fallback if somehow empty
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r)

    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
