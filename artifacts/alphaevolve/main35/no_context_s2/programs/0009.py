"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np

def construct_packing(n, time_budget):
    start_time = time.perf_counter()
    
    best_centers = None
    best_radii = None
    best_score = -1.0
    
    num_restarts = max(10, int(time_budget * 5))
    for seed in range(num_restarts):
        if time.perf_counter() - start_time > time_budget * 0.75:
            break
            
        rng = np.random.default_rng(seed)
        
        # Initial guess: perturbed grid or random positions
        k = int(np.ceil(np.sqrt(n)))
        xs = np.linspace(0.1, 0.9, k)
        ys = np.linspace(0.1, 0.9, k)
        xx, yy = np.meshgrid(xs, ys)
        centers = np.column_stack([xx.ravel(), yy.ravel()])[:n]
        centers += rng.uniform(-0.03, 0.03, centers.shape)
        centers = np.clip(centers, 0.1, 0.9)
        
        radii = np.full(n, 0.03)
        
        # Physics relaxation: alternate moving centers and growing radii
        for _ in range(40):
            if time.perf_counter() - start_time > time_budget * 0.9:
                break
            
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            
            r_bound = np.minimum(
                np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
                np.minimum(centers[:, 1], 1.0 - centers[:, 1])
            )
            
            for _sub in range(5):
                r_other = np.minimum(r_bound, 0.5 * np.min(dist - radii[None, :], axis=1))
                radii = np.maximum(0.001, np.minimum(r_bound, r_other))
            
            force = np.zeros_like(centers)
            for i in range(n):
                for j in range(i + 1, n):
                    d = dist[i, j]
                    min_d = radii[i] + radii[j]
                    if d < min_d + 0.08:
                        if d < 1e-5:
                            dir_vec = rng.uniform(-1, 1, 2)
                            dir_vec /= np.linalg.norm(dir_vec)
                        else:
                            dir_vec = diff[i, j] / d
                        overlap = (min_d - d) if d < min_d else -0.01 * (d - min_d)
                        force[i] += dir_vec * max(0.0, overlap + 0.01)
                        force[j] -= dir_vec * max(0.0, overlap + 0.01)
            
            for i in range(n):
                r_i = radii[i]
                force[i, 0] += max(0.0, r_i - centers[i, 0]) * 3.0
                force[i, 0] -= max(0.0, centers[i, 0] - (1.0 - r_i)) * 3.0
                force[i, 1] += max(0.0, r_i - centers[i, 1]) * 3.0
                force[i, 1] -= max(0.0, centers[i, 1] - (1.0 - r_i)) * 3.0
                
            centers += force * 0.1
            centers[:, 0] = np.clip(centers[:, 0], radii, 1.0 - radii)
            centers[:, 1] = np.clip(centers[:, 1], radii, 1.0 - radii)
            
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        r_bound = np.minimum(
            np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
            np.minimum(centers[:, 1], 1.0 - centers[:, 1])
        )
        for _sub in range(15):
            r_other = np.minimum(r_bound, np.min(dist - radii[None, :], axis=1))
            radii = np.maximum(0.001, np.minimum(r_bound, r_other))
            
        score = np.sum(radii)
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_radii = radii.copy()
            
    if best_centers is None:
        k = int(np.ceil(np.sqrt(n)))
        r = 0.5 / k
        best_centers = np.array([[(2 * i + 1) * r, (2 * j + 1) * r] for i in range(k) for j in range(k)][:n])
        best_radii = np.full(n, r * 0.99)
        
    return best_centers, best_radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
