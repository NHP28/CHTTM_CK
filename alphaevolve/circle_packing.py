"""Problem definition and verifier for appendix B.12 of the AlphaEvolve paper.

Pack n disjoint circles inside the unit square so that the sum of their radii is
as large as possible. A construction is a list of centers (x_i, y_i) and radii r_i.

    maximise    sum_i r_i
    subject to  r_i <= x_i <= 1 - r_i,  r_i <= y_i <= 1 - r_i      (inside the square)
                ||c_i - c_j|| >= r_i + r_j   for every i < j        (no overlap)
                r_i > 0

The verifier never trusts the program that produced the construction: every
constraint is recomputed here from the raw numbers.
"""
from __future__ import annotations

import numpy as np

# Values reported in appendix B.12 (arXiv:2506.13131). "previous" is the state of
# the art cited by the paper, "alphaevolve" is the value the paper reports.
PAPER_RESULTS = {
    26: {'previous': 2.634, 'alphaevolve': 2.635},
    32: {'previous': 2.936, 'alphaevolve': 2.937},
}

# Numerical slack allowed on every constraint. The paper's improvement is 1e-3,
# six orders of magnitude larger, so the slack cannot create a fake record.
TOLERANCE = 1e-9


def validate(centers, radii, n, tol=TOLERANCE):
    """Check a construction and return {'valid', 'reason', 'sum_radii', ...}."""

    def invalid(reason):
        return {'valid': False, 'reason': reason, 'sum_radii': 0.0}

    try:
        c = np.asarray(centers, dtype=float)
        r = np.asarray(radii, dtype=float)
    except (TypeError, ValueError):
        return invalid('centers/radii are not numeric arrays')
    if c.shape != (n, 2) or r.shape != (n,):
        return invalid(f'expected centers shape ({n}, 2) and radii shape ({n},), got {c.shape} and {r.shape}')
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
        return invalid('non-finite value in centers or radii')
    if np.any(r <= 0):
        return invalid(f'radius {int(np.argmin(r))} is not positive ({r.min():.3e})')

    # Distance from each circle to the nearest side of the square (negative = sticks out).
    margin = np.minimum(c - r[:, None], 1.0 - c - r[:, None])
    if margin.min() < -tol:
        worst = int(np.argmin(margin.min(axis=1)))
        return invalid(f'circle {worst} leaves the unit square by {-margin.min():.3e}')

    # Gap between every pair of circles (negative = overlap).
    min_gap = float('inf')
    if n > 1:
        i, j = np.triu_indices(n, 1)
        gaps = np.sqrt(((c[i] - c[j]) ** 2).sum(axis=1)) - (r[i] + r[j])
        worst = int(np.argmin(gaps))
        min_gap = float(gaps[worst])
        if min_gap < -tol:
            return invalid(f'circles {int(i[worst])} and {int(j[worst])} overlap by {-min_gap:.3e}')

    return {'valid': True, 'reason': '', 'sum_radii': float(r.sum()),
            'min_boundary_margin': float(margin.min()), 'min_pair_gap': min_gap,
            'radius_std': float(r.std()), 'radius_min': float(r.min()), 'radius_max': float(r.max())}
