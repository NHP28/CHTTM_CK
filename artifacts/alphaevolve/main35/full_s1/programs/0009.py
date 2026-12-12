"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    start_time = time.perf_counter()

    def get_initial_guesses(n):
        guesses = []
        
        # 1. Hexagonal/Triangular lattice variations
        for rows in range(3, 7):
            cols = int(np.ceil(n / rows))
            centers = []
            for i in range(rows):
                for j in range(cols):
                    if len(centers) >= n:
                        break
                    x = (j + 0.5 * (i % 2) + 0.5) / (cols + 0.5)
                    y = (i + 0.5) / (rows + 0.5)
                    x = np.clip(x, 0.08, 0.92)
                    y = np.clip(y, 0.08, 0.92)
                    centers.append([x, y])
            if len(centers) == n:
                c = np.array(centers)
                r = np.full(n, 0.05)
                guesses.append(np.hstack([c, r[:, None]]))

        # 2. Corner and edge biased + random interior
        np.random.seed(1337)
        for _ in range(12):
            centers = []
            radii = []
            # Place larger circles at corners and edges
            corners = [
                [0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88],
                [0.5, 0.12], [0.12, 0.5], [0.88, 0.5], [0.5, 0.88], [0.5, 0.5],
                [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]
            ]
            for pt in corners:
                if len(centers) < n:
                    centers.append(pt)
                    radii.append(0.10)
            while len(centers) < n:
                centers.append([np.random.uniform(0.15, 0.85), np.random.uniform(0.15, 0.85)])
                radii.append(0.05)
            c = np.array(centers[:n])
            r = np.array(radii[:n])
            guesses.append(np.hstack([c, r[:, None]]))

        # 3. Concentric rings / layered structures
        centers = []
        radii = []
        # Center circle
        centers.append([0.5, 0.5])
        radii.append(0.12)
        # Inner ring
        for i in range(8):
            if len(centers) < n:
                angle = 2 * np.pi * i / 8
                centers.append([0.5 + 0.25 * np.cos(angle), 0.5 + 0.25 * np.sin(angle)])
                radii.append(0.08)
        # Outer ring / fillers
        while len(centers) < n:
            angle = 2 * np.pi * len(centers) / (n - len(centers) + 1)
            centers.append([0.5 + 0.38 * np.cos(angle), 0.5 + 0.38 * np.sin(angle)])
            radii.append(0.05)
        c = np.array(centers[:n])
        r = np.array(radii[:n])
        guesses.append(np.hstack([c, r[:, None]]))

        return guesses

    best_score = -1.0
    best_c = None
    best_r = None

    guesses = get_initial_guesses(n)
    
    # Add perturbed versions to explore local neighborhoods
    extra_guesses = []
    for g in guesses:
        for _ in range(4):
            g_pert = g.copy()
            g_pert[:, :2] += np.random.normal(0, 0.015, g_pert[:, :2].shape)
            g_pert[:, :2] = np.clip(g_pert[:, :2], 0.05, 0.95)
            g_pert[:, 2] = np.clip(g_pert[:, 2] * np.random.uniform(0.85, 1.15, n), 0.01, 0.3)
            extra_guesses.append(g_pert)
    guesses.extend(extra_guesses)

    for x0 in guesses:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        flat_x0 = x0.flatten()

        def objective(x):
            return -np.sum(x[2 * n:])

        cons = []

        # Containment constraints
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[idx] - x[2 * n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[idx] - x[2 * n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[n + idx] - x[2 * n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[n + idx] - x[2 * n + idx]})

        # Non-overlap constraints
        for i in range(n):
            for j in range(i + 1, n):
                cons.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i, j=j: (
                        (x[i] - x[j])**2 + (x[n + i] - x[n + j])**2
                    )**0.5 - (x[2 * n + i] + x[2 * n + j])
                })

        bounds = [(0.0, 1.0)] * (2 * n) + [(0.001, 0.5)] * n

        try:
            res = minimize(
                objective,
                flat_x0,
                method='SLSQP',
                bounds=bounds,
                constraints=cons,
                options={'maxiter': 300, 'ftol': 1e-7}
            )

            if res.success or res.fun < 0:
                current_score = -res.fun
                if current_score > best_score:
                    sol = res.x
                    c = np.column_stack([sol[:n], sol[n:2*n]])
                    r = sol[2*n:]
                    
                    # Strict validation
                    valid = True
                    if np.any(c[:, 0] - r < -1e-9) or np.any(c[:, 0] + r > 1 + 1e-9) or \
                       np.any(c[:, 1] - r < -1e-9) or np.any(c[:, 1] + r > 1 + 1e-9) or \
                       np.any(r <= 0):
                        valid = False
                    
                    if valid:
                        for i in range(n):
                            for j in range(i + 1, n):
                                dist = np.linalg.norm(c[i] - c[j])
                                if dist < (r[i] + r[j] - 1e-9):
                                    valid = False
                                    break
                            if not valid:
                                break

                    if valid:
                        best_score = current_score
                        best_c = c.copy()
                        best_r = r.copy()
        except Exception:
            continue

    if best_c is not None:
        best_r *= 0.99999
        return best_c, best_r

    # Fallback to standard grid packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
