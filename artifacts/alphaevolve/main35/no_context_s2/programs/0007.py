"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    # Initialize with a regular grid or perturbed grid
    k = int(np.ceil(np.sqrt(n)))
    centers = []
    for i in range(k):
        for j in range(k):
            if len(centers) >= n:
                break
            x = (i + 0.5) / k
            y = (j + 0.5) / k
            centers.append([x, y])
    centers = np.array(centers[:n], dtype=float)
    # Add slight random perturbation to break symmetry
    np.random.seed(42)
    centers += np.random.uniform(-0.01, 0.01, centers.shape)
    centers = np.clip(centers, 0.05, 0.95)
    
    radii = np.full(n, 0.02)
    
    # Physics-based relaxation and growth
    # We iteratively push overlapping circles apart and grow them.
    max_iter = 300
    for iteration in range(max_iter):
        if time.perf_counter() - start_time > time_budget - 0.2:
            break
            
        # Grow radii slightly
        radii += 0.001
        
        # Enforce boundary constraints
        radii = np.clip(radii, 1e-4, 0.5)
        centers[:, 0] = np.clip(centers[:, 0], radii, 1 - radii)
        centers[:, 1] = np.clip(centers[:, 1], radii, 1 - radii)
        
        # Compute forces
        forces = np.zeros_like(centers)
        
        # Boundary forces
        for i in range(n):
            r = radii[i]
            x, y = centers[i]
            if x - r < 0:
                forces[i, 0] += (r - x) * 10.0
            elif x + r > 1:
                forces[i, 0] += (1 - r - x) * 10.0
            if y - r < 0:
                forces[i, 1] += (r - y) * 10.0
            elif y + r > 1:
                forces[i, 1] += (1 - r - y) * 10.0
                
        # Pairwise forces
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]  # (n, n, 2)
        dist = np.sqrt(np.sum(diff**2, axis=-1)) + 1e-12
        min_dist = radii[:, np.newaxis] + radii[np.newaxis, :]
        
        overlap = min_dist - dist
        # Consider only pairs that overlap
        mask = (overlap > 0) & (np.eye(n) == 0)
        
        if np.any(mask):
            # Direction of push: from j to i
            direction = diff / dist[..., np.newaxis]
            force_mag = overlap * mask
            forces += np.sum(direction * force_mag[..., np.newaxis], axis=1) * 5.0
            
            # Shrink overlapping radii slightly to help resolve constraints
            radii[np.any(mask, axis=1)] *= 0.995
            
        centers += forces * 0.02
        centers[:, 0] = np.clip(centers[:, 0], radii, 1 - radii)
        centers[:, 1] = np.clip(centers[:, 1], radii, 1 - radii)

    # Final fine-tuning / greedy individual growth to maximize radii safely
    for _ in range(50):
        if time.perf_counter() - start_time > time_budget - 0.1:
            break
        improved = False
        for i in range(n):
            # Find max possible radius for circle i
            max_r = min(centers[i, 0], 1 - centers[i, 0], centers[i, 1], 1 - centers[i, 1])
            for j in range(n):
                if i == j:
                    continue
                d = np.linalg.norm(centers[i] - centers[j])
                max_r = min(max_r, d - radii[j])
            if max_r > radii[i]:
                radii[i] = max(radii[i], radii[i] * 0.8 + max_r * 0.2)
                improved = True
        if not improved:
            break

    # Verify validity strictly and fallback if needed
    valid = True
    for i in range(n):
        r = radii[i]
        cx, cy = centers[i]
        if cx - r < -1e-9 or cx + r > 1 + 1e-9 or cy - r < -1e-9 or cy + r > 1 + 1e-9 or r <= 0:
            valid = False
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            if d < radii[i] + radii[j] - 1e-9:
                valid = False

    if not valid:
        # Fallback to safe grid packing
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / (k + 0.5)
        grid_centers = []
        for i in range(k):
            for j in range(k):
                if len(grid_centers) < n:
                    grid_centers.append([(i + 0.5) / k, (j + 0.5) / k])
        centers = np.array(grid_centers[:n])
        radii = np.full(n, 0.4 / k)

    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
