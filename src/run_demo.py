"""Entry point for the toy demo. Toy illustration on synthetic data.

Question asked by the toy: when one macro factor is shared by every MXFP4
group in a weight row, how often do cheaper scoring rules pick a different
factor than the rule that scores the full output error e^T H e, and how does
that depend on how strongly activations are correlated across groups?

Three scoring rules over the same 16 toy candidates:
  weight MSE rule      : smallest sum of squared weight errors
  within-group H rule  : smallest e^T H e with H cut to its 32x32 diagonal blocks
  dense H rule         : smallest full e^T H e (the toy's reference)

Everything (sizes, candidate set, activation model) is the toy's own choice.
Nothing here says anything about real models or any published number.

Inspired by Zhao et al., MacroFit: Hardware-Efficient Macro Scaling for MXFP4
Quantization (arXiv:2612.40738).

Run from the repo root:  python3 src/run_demo.py
"""

import json
import os
import time

from toy_mxfp4 import candidates, make_layer, row_stats, scores
from plotting import save_figure

SEED = 0
N_ROWS = 256          # rows (output channels) in the synthetic layer
WIDTH = 256           # row width, so 8 MXFP4 groups of 32
K_LATENT = 4          # number of shared latent activation factors
N_CAND = 16           # toy macro factor candidates
RHOS = [0.0, 0.1, 0.25, 0.5, 0.7, 0.85, 0.95]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


def argmin(vals):
    """Index of the smallest value (first one on ties)."""
    return min(range(len(vals)), key=vals.__getitem__)


def analyze(all_stats, rho):
    """Summarize one activation-correlation setting over all rows.

    Returns percentages of rows where each cheap rule disagrees with the
    dense H rule, the mean relative excess dense output error of each cheap
    pick (percent), the mean |cross| / within ratio over all row-candidate
    pairs, and the fraction of pairs whose cross-group term is negative.
    """
    n_rows = len(all_stats)
    dis_w = 0
    dis_bd = 0
    gap_w = 0.0
    gap_bd = 0.0
    ratio_sum = 0.0
    n_neg = 0
    n_pairs = 0
    for stats in all_stats:
        sc = [scores(st, rho, K_LATENT) for st in stats]
        dense = [x[3] for x in sc]
        best = argmin(dense)
        pick_w = argmin([x[0] for x in sc])
        pick_bd = argmin([x[1] for x in sc])
        dis_w += int(pick_w != best)
        dis_bd += int(pick_bd != best)
        gap_w += dense[pick_w] / dense[best] - 1.0
        gap_bd += dense[pick_bd] / dense[best] - 1.0
        for _, within, cross, _ in sc:
            ratio_sum += abs(cross) / max(within, 1e-30)
            n_neg += int(cross < 0.0)
            n_pairs += 1
    return {
        "dis_w": 100.0 * dis_w / n_rows,
        "dis_bd": 100.0 * dis_bd / n_rows,
        "gap_w": 100.0 * gap_w / n_rows,
        "gap_bd": 100.0 * gap_bd / n_rows,
        "xratio": ratio_sum / n_pairs,
        "cancel": n_neg / n_pairs,
    }


def main():
    t0 = time.time()
    cands = candidates(N_CAND)
    s, G, rows = make_layer(SEED, N_ROWS, WIDTH, K_LATENT)

    # Quantize every row with every candidate once. The per-candidate
    # summaries do not depend on rho, so the sweep below is cheap.
    all_stats = [row_stats(w, s, G, K_LATENT, cands) for w in rows]
    summary = [analyze(all_stats, rho) for rho in RHOS]

    os.makedirs(OUT_DIR, exist_ok=True)

    print("Toy illustration on synthetic data (one synthetic layer, "
          "%d rows x %d, %d candidates)." % (N_ROWS, WIDTH, N_CAND))
    print("Columns: percent of rows where a rule disagrees with the dense H rule,")
    print("mean excess output error of that pick (percent), mean |cross|/within,")
    print("and fraction of candidates whose cross-group term is negative.")
    print()
    print("  rho  wMSE!=dense  withinH!=dense  wMSE gap%  withinH gap%  |cross|/within  cross<0")
    for rho, r in zip(RHOS, summary):
        print("%5.2f  %11.1f  %14.1f  %9.3f  %12.3f  %14.3f  %7.3f" % (
            rho, r["dis_w"], r["dis_bd"], r["gap_w"], r["gap_bd"],
            r["xratio"], r["cancel"]))

    i0 = RHOS.index(0.0)
    i5 = RHOS.index(0.5)
    i95 = RHOS.index(0.95)
    results = {
        "rows": N_ROWS,
        "row_width": WIDTH,
        "candidates": N_CAND,
        "dis_w_rho0_pct": round(summary[i0]["dis_w"], 2),
        "dis_w_rho95_pct": round(summary[i95]["dis_w"], 2),
        "dis_bd_rho0_pct": round(summary[i0]["dis_bd"], 2),
        "dis_bd_rho95_pct": round(summary[i95]["dis_bd"], 2),
        "xratio_rho50": round(summary[i5]["xratio"], 4),
        "xratio_rho95": round(summary[i95]["xratio"], 4),
        "gap_w_rho95_pct": round(summary[i95]["gap_w"], 4),
        "gap_bd_rho95_pct": round(summary[i95]["gap_bd"], 4),
        "cancel_rho95": round(summary[i95]["cancel"], 4),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    panels = [
        {
            "title": "Pick differs from dense-H pick",
            "xlabel": "rho, latent share of activation variance",
            "ylabel": "rows (%)",
            "series": [
                ("weight MSE rule", [r["dis_w"] for r in summary]),
                ("within-group H rule", [r["dis_bd"] for r in summary]),
            ],
        },
        {
            "title": "Extra output error of the pick",
            "xlabel": "rho, latent share of activation variance",
            "ylabel": "mean excess over best (%)",
            "series": [
                ("weight MSE rule", [r["gap_w"] for r in summary]),
                ("within-group H rule", [r["gap_bd"] for r in summary]),
            ],
        },
    ]
    backend = save_figure(os.path.join(OUT_DIR, "figure.png"), RHOS, panels,
                          "Toy per-row MXFP4 macro factor (synthetic data)")

    print()
    print("Wrote results/results.json and results/figure.png (figure via %s)." % backend)
    print("Runtime: %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
