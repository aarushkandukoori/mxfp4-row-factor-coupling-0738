"""Toy MXFP4 quantizer with one shared macro factor per output row.

Toy illustration on synthetic data. Pure standard library Python, so it runs
on any Python 3 install without numpy. All design choices here (candidate
set, activation model, sizes, weight distribution) are the toy's own.

Inspired by Zhao et al., MacroFit: Hardware-Efficient Macro Scaling for MXFP4
Quantization (arXiv:2612.40738).

Activation model (never sampled, used analytically):
    x = sqrt(rho / k) * S G f + sqrt(1 - rho) * S z,   f, z standard normal
so the second moment is
    H = (rho / k) * (S G)(S G)^T + (1 - rho) * S^2
with S = diag(channel scales) and G a fixed width x k Gaussian loading matrix.
The latent factors f correlate channels both inside a group and across
groups. rho = 0 gives a diagonal H.
"""

import math
import random

GROUP = 32          # MXFP4 block size: 32 E2M1 values share one E8M0 scale
E2M1_MAX = 6.0      # largest E2M1 magnitude


def candidates(n=16):
    """Toy macro factor set: n values spaced evenly in log2 over [1, 2)."""
    return [2.0 ** (i / n) for i in range(n)]


def e2m1_round(a):
    """Round a non-negative value to the nearest E2M1 magnitude.

    The E2M1 grid is 0, 0.5, 1, 1.5, 2, 3, 4, 6. Values above 6 saturate.
    """
    if a >= E2M1_MAX:
        return E2M1_MAX
    if a < 2.0:
        return math.floor(a * 2.0 + 0.5) / 2.0
    if a < 4.0:
        return float(math.floor(a + 0.5))
    return math.floor(a / 2.0 + 0.5) * 2.0


def mxfp4_group(vals):
    """Round-to-nearest MXFP4 for one group.

    The shared scale is a power of two (E8M0 style) taken from the group
    max: 2^(floor(log2(amax)) - 2), since the largest E2M1 exponent is 2.
    """
    amax = max(abs(v) for v in vals)
    if amax == 0.0:
        return [0.0] * len(vals)
    scale = 2.0 ** (math.floor(math.log2(amax)) - 2)
    inv = 1.0 / scale
    return [math.copysign(e2m1_round(abs(v) * inv), v) * scale for v in vals]


def quantize_row(w, m):
    """Divide a row by macro factor m, apply group-32 MXFP4 RTN, multiply by m.

    One m per row means the factor could be undone once on the finished dot
    product. In the toy we simply fold it back into the dequantized weights.
    """
    inv = 1.0 / m
    out = []
    for start in range(0, len(w), GROUP):
        scaled = [v * inv for v in w[start:start + GROUP]]
        out.extend(q * m for q in mxfp4_group(scaled))
    return out


def student_t(rng, dof):
    """One Student-t draw built from standard library Gaussians."""
    z = rng.gauss(0.0, 1.0)
    chi = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(dof))
    return z / math.sqrt(chi / dof)


def make_layer(seed, n_rows, width, k):
    """Build one synthetic layer with a fixed seed.

    Returns channel scales s (width), latent loadings G (width x k) and
    weight rows (n_rows x width, Student-t with 5 dof and a per-row scale).
    """
    rng = random.Random(seed)
    s = [math.exp(0.5 * rng.gauss(0.0, 1.0)) for _ in range(width)]
    G = [[rng.gauss(0.0, 1.0) for _ in range(k)] for _ in range(width)]
    rows = []
    for _ in range(n_rows):
        row_scale = math.exp(0.3 * rng.gauss(0.0, 1.0))
        rows.append([row_scale * student_t(rng, 5) for _ in range(width)])
    return s, G, rows


def row_stats(w, s, G, k, cands):
    """Quantize one row with every candidate and keep rho-free summaries.

    For each candidate m, with weight error e = w - Q_m(w), returns:
      W = sum_j e_j^2                       (weight MSE, unnormalized)
      D = sum_j s_j^2 e_j^2                 (diagonal part of e^T H e)
      P = [G_g^T (s * e)_g for each group]  (per-group latent projections)
    These are enough to get e^T H e and its split for any rho.
    """
    width = len(w)
    stats = []
    for m in cands:
        q = quantize_row(w, m)
        e = [a - b for a, b in zip(w, q)]
        W = sum(x * x for x in e)
        se = [sj * x for sj, x in zip(s, e)]
        D = sum(x * x for x in se)
        P = []
        for start in range(0, width, GROUP):
            p = [0.0] * k
            for j in range(start, start + GROUP):
                v = se[j]
                if v != 0.0:
                    gj = G[j]
                    for c in range(k):
                        p[c] += gj[c] * v
            P.append(p)
        stats.append((W, D, P))
    return stats


def scores(stat, rho, k):
    """Scores for one candidate at activation correlation rho.

    Returns (weight_mse, within, cross, dense) where
      within = sum over groups of e_g^T H_gg e_g   (block-diagonal H)
      dense  = e^T H e                             (full H)
      cross  = dense - within                      (cross-group terms)
    A negative cross term means errors in different groups partly cancel
    in the dot product.
    """
    W, D, P = stat
    a = rho / k
    within_lat = 0.0
    total = [0.0] * k
    for p in P:
        for c in range(k):
            within_lat += p[c] * p[c]
            total[c] += p[c]
    dense_lat = sum(t * t for t in total)
    within = a * within_lat + (1.0 - rho) * D
    dense = a * dense_lat + (1.0 - rho) * D
    return W, within, dense - within, dense
