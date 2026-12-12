"""Initial program: n equal circles on a square grid (sum of radii 26/12 = 2.1667 for n = 26)."""


# EVOLVE-BLOCK-START
import time
import numpy as np
from scipy.optimize import minimize


def construct_packing(n, time_budget):
    """Return (centers, radii) for n disjoint circles inside the unit square.

    centers: array of shape (n, 2) with the (x, y) position of every circle.
    radii:   array of shape (n,) with the positive radius of every circle.
    time_budget: seconds this function may run before it has to return.
    """
    start_time = time.perf_counter()

    def get_initial_guesses(n):
        guesses = []
        # 1. Hexagonal/Triangular lattice configurations
        for rows in range(3, 7):
            cols = int(np.ceil(n / rows))
            centers = []
            for i in range(rows):
                for j in range(cols):
                    if len(centers) >= n:
                        break
                    x = (j + 0.5 * (i % 2) + 0.5) / (cols + 0.5)
                    y = (i + 0.5) / (rows + 0.5)
                    x = np.clip(x, 0.1, 0.9)
                    y = np.clip(y, 0.1, 0.9)
                    centers.append([x, y])
            if len(centers) == n:
                c = np.array(centers)
                r = np.full(n, 0.05)
                guesses.append(np.hstack([c, r[:, None]]))

        # 2. Corner and edge biased + random interior
        np.random.seed(42)
        for _ in range(15):
            centers = []
            radii = []
            corners = [
                [0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85],
                [0.5, 0.15], [0.15, 0.5], [0.85, 0.5], [0.5, 0.85],
                [0.5, 0.5], [0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7]
            ]
            for pt in corners:
                if len(centers) < n:
                    centers.append(pt)
                    radii.append(0.10)
            while len(centers) < n:
                centers.append([np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)])
                radii.append(0.04)
            c = np.array(centers[:n])
            r = np.array(radii[:n])
            guesses.append(np.hstack([c, r[:, None]]))

        # 3. Simple grid with varied radii
        k = int(np.ceil(np.sqrt(n)))
        r_base = 0.4 / k
        centers = []
        radii = []
        for i in range(k):
            for j in range(k):
                if len(centers) < n:
                    centers.append([(2 * i + 1) / (2 * k), (2 * j + 1) / (2 * k)])
                    if (i == 0 or i == k-1) and (j == 0 or j == k-1):
                        radii.append(r_base * 1.4)
                    else:
                        radii.append(r_base * 0.85)
        c = np.array(centers[:n])
        r = np.array(radii[:n])
        guesses.append(np.hstack([c, r[:, None]]))

        return guesses

    best_score = -1.0
    best_c = None
    best_r = None

    guesses = get_initial_guesses(n)
    extra_guesses = []
    for g in guesses:
        for _ in range(3):
            g_pert = g.copy()
            g_pert[:, :2] += np.random.normal(0, 0.015, g_pert[:, :2].shape)
            g_pert[:, :2] = np.clip(g_pert[:, :2], 0.05, 0.95)
            g_pert[:, 2] = np.clip(g_pert[:, 2] * np.random.uniform(0.7, 1.3, n), 0.005, 0.35)
            extra_guesses.append(g_pert)
    guesses.extend(extra_guesses)

    for x0 in guesses:
        if time.perf_counter() - start_time > time_budget * 0.85:
            break

        flat_x0 = x0.flatten()

        def objective(x):
            return -np.sum(x[2 * n:])

        cons = []
        for i in range(n):
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[idx] - x[2 * n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[idx] - x[2 * n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: x[n + idx] - x[2 * n + idx]})
            cons.append({'type': 'ineq', 'fun': lambda x, idx=i: 1.0 - x[n + idx] - x[2 * n + idx]})

        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for i, j in pairs:
            cons.append({
                'type': 'ineq',
                'fun': lambda x, i=i, j=j: ((x[i] - x[j])**2 + (x[n + i] - x[n + j])**2)**0.5 - (x[2 * n + i] + x[2 * n + j])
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
        best_r *= 0.999995
        return best_c, best_r

    # Fallback to safe grid packing
    k = int(np.ceil(np.sqrt(n)))
    r = 0.45 / k
    centers = np.array([[(2 * i + 1) * 0.5 / k, (2 * j + 1) * 0.5 / k] for i in range(k) for j in range(k)][:n])
    radii = np.full(n, r)
    return centers, radii
# EVOLVE-BLOCK-END


def run_packing(n=26, time_budget=10.0):
    return construct_packing(n, time_budget)
