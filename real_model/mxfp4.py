"""MXFP4 quantizers used by the real-model check (PyTorch).

Follows the setup described in Zhao et al., MacroFit (arXiv:2612.40738):
  - group-32 MXFP4, E2M1 values, even-rounded E8M0 block scale (paper Appendix B):
    for a group max a = m * 2^e with m in [1, 2), the scale is 2^(e-2) if m < 7/4, else 2^(e-1)
  - one weight macro factor per output row, from C = {1 + j/16 : j = 0..15}:
    w_hat(c) = Q_w(c * w) / c
  - MBS-static activation factor per token (paper Appendix D), used only in the W4A4 setting.

E2M1 rounding is round-to-nearest with ties away from zero, which reproduces the
paper's Appendix C table (the midpoint 5 rounds to 6).
"""

import torch

GROUP = 32
E2M1_MAX = 6.0
CANDIDATES = [1.0 + j / 16.0 for j in range(16)]


def exponent(a):
    """floor(log2(a)) for a > 0, exact (fixes float rounding of log2 near powers of two)."""
    e = torch.floor(torch.log2(a))
    e = torch.where(torch.pow(2.0, e) > a, e - 1, e)
    e = torch.where(torch.pow(2.0, e + 1) <= a, e + 1, e)
    return e


def e2m1_round(u):
    """Round non-negative u to the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, ties away from zero, clip at 6."""
    u = u.clamp(max=E2M1_MAX)
    # step size of the grid in each range
    step = torch.where(u < 2.0, torch.full_like(u, 0.5),
                       torch.where(u < 4.0, torch.ones_like(u), torch.full_like(u, 2.0)))
    q = torch.floor(u / step + 0.5) * step
    return q.clamp(max=E2M1_MAX)


def mxfp4(x):
    """Group-32 MXFP4 quantize-dequantize along the last dim (length divisible by 32). fp32 in, fp32 out."""
    shape = x.shape
    g = x.reshape(*shape[:-1], shape[-1] // GROUP, GROUP)
    amax = g.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    e = exponent(safe)                  # safe = m * 2^e
    m = safe / torch.pow(2.0, e)        # m in [1, 2)
    exp = torch.where(m < 1.75, e - 2, e - 1)
    scale = torch.pow(2.0, exp)
    u = g.abs() / scale
    q = torch.sign(g) * e2m1_round(u) * scale
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return q.reshape(shape)


def quantize_rows(w, c):
    """w: (m, d) fp32, c: (m,) or scalar row factors. Returns Q_w(c w) / c."""
    if not torch.is_tensor(c):
        return mxfp4(w * c) / c
    c = c.reshape(-1, 1)
    return mxfp4(w * c) / c


def mbs_static_factor(x):
    """Per-token MBS-static factor (paper Appendix D): top 8 fraction bits of 6 / max|x_t|."""
    amax = x.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-30)
    v = 6.0 / amax
    frac = v / torch.pow(2.0, exponent(v)) - 1.0   # fraction f of v = 1.f * 2^e, in [0, 1)
    mt = torch.floor(frac * 256.0)
    ca = 1.0 + mt / 256.0
    allzero = x.abs().amax(dim=-1, keepdim=True) == 0
    return torch.where(allzero, torch.ones_like(ca), ca)


def quantize_act(x):
    """W4A4 activation path: X_hat = Q_mx(ca * x) / ca with one ca per token. Returns fp32."""
    xf = x.float()
    ca = mbs_static_factor(xf)
    return mxfp4(xf * ca) / ca
