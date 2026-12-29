"""Checks the quantizer against the worked example in Appendix C of the MacroFit paper.

Run: python3 real_model/test_mxfp4.py
"""

from fractions import Fraction

import torch

from mxfp4 import CANDIDATES, e2m1_round, mxfp4, quantize_rows


def test_e2m1_grid():
    u = torch.tensor([0.0, 0.2, 0.25, 0.7, 1.24, 1.25, 2.4, 2.5, 3.6, 4.9, 5.0, 7.0])
    want = torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 4.0, 6.0, 6.0])
    assert torch.equal(e2m1_round(u), want), e2m1_round(u)


def test_even_rounded_scale():
    # group max 1.75 * 2^0 is the even-rounding boundary: scale 2^-1, max maps to 3.5 -> 4 -> 2.0
    g = torch.zeros(32)
    g[0] = 1.75
    assert mxfp4(g)[0].item() == 2.0
    g[0] = 1.70  # below 7/4: scale 2^-2, 6.8 clips to 6 -> 1.5
    assert mxfp4(g)[0].item() == 1.5


def test_appendix_c_table():
    """(a_k, b_k) for k = 16..31 and the Dense / Block-B winners from Proposition 1."""
    B = 32
    w = torch.cat([torch.ones(B), torch.full((B,), 15.0 / 8.0)]).reshape(1, -1).double()
    want = {}
    for k in range(16, 32):
        if k <= 19:
            want[k] = (1.0, 2.0)
        elif k <= 21:
            want[k] = (1.5, 2.0)
        elif k <= 27:
            want[k] = (1.5, 3.0)
        elif k <= 29:
            want[k] = (2.0, 3.0)
        else:
            want[k] = (2.0, 4.0)
    I = torch.eye(B, dtype=torch.float64)
    Hp = torch.cat([torch.cat([4 * I, 3 * I], 1), torch.cat([3 * I, 4 * I], 1)], 0)
    Hm = torch.cat([torch.cat([4 * I, -3 * I], 1), torch.cat([-3 * I, 4 * I], 1)], 0)
    dense_p, dense_m, block = [], [], []
    for k in range(16, 32):
        c = k / 16.0
        assert abs(c - CANDIDATES[k - 16]) < 1e-12
        q = mxfp4((w * c).float()).double()
        a, b = q[0, 0].item(), q[0, B].item()
        assert (a, b) == want[k], (k, a, b)
        e = (quantize_rows(w.float(), c).double() - w)[0]
        dense_p.append((e @ Hp @ e).item())
        dense_m.append((e @ Hm @ e).item())
        block.append((e[:B] @ (4 * I) @ e[:B] + e[B:] @ (4 * I) @ e[B:]).item())
    k_p = 16 + min(range(16), key=dense_p.__getitem__)
    k_m = 16 + min(range(16), key=dense_m.__getitem__)
    k_b = 16 + min(range(16), key=block.__getitem__)
    assert (k_p, k_m, k_b) == (25, 26, 17), (k_p, k_m, k_b)
    # normalized losses l(k) = L / (4B) from the paper's table
    for k, table in ((25, Fraction(37, 40000)), (26, Fraction(109, 10816)), (17, Fraction(53, 18496))):
        got = dense_p[k - 16] / (4 * B)
        assert abs(got - float(table)) < 1e-6 * float(table) + 1e-9, (k, got, float(table))
    assert abs(dense_m[26 - 16] / (4 * B) - 37 / 10816) < 1e-8


if __name__ == "__main__":
    test_e2m1_grid()
    test_even_rounded_scale()
    test_appendix_c_table()
    print("all quantizer checks passed (Appendix C example reproduced: Dense picks k=25 / k=26, Block-B picks k=17)")
