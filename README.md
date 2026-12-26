# Cross-group coupling in per-row MXFP4 macro factors

A pure-Python toy that sweeps activation correlation and measures how often cheaper scoring rules pick a different per-row MXFP4 macro factor than the full output-error rule.

Inspired by Zhao et al., MacroFit: Hardware-Efficient Macro Scaling for MXFP4 Quantization (arXiv:2612.40738). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/mxfp4-row-factor-coupling-0738/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Rows in the synthetic layer | 256 |
| Row width (weights per row) | 256 |
| Candidate macro factors per row | 16 |
| Weight-MSE rule differs from dense, rho 0 (%) | 67.58 |
| Weight-MSE rule differs from dense, rho 0.95 (%) | 87.89 |
| Within-group rule differs from dense, rho 0 (%) | 0.0 |
| Within-group rule differs from dense, rho 0.95 (%) | 85.94 |
| Mean |cross| / within ratio, rho 0.5 | 0.2261 |
| Mean |cross| / within ratio, rho 0.95 | 0.4543 |
| Extra output error, weight-MSE pick, rho 0.95 (%) | 321.4893 |
| Extra output error, within-group pick, rho 0.95 (%) | 183.6679 |
| Share of candidates with negative cross term, rho 0.95 | 0.5669 |

- In this toy run on one synthetic layer of 256 rows, the weight-MSE rule picked a different macro factor than the dense H rule in 67.6 percent of rows even at rho 0.00, rising to 87.9 percent at rho 0.95.
- At rho 0.00 the cross-group term was exactly zero and the within-group rule matched the dense rule in every row (0.0 percent disagreement), which served as a sanity check.
- As rho grew, the within-group rule disagreed with the dense rule more often, from 32.0 percent of rows at rho 0.10 to 85.9 percent at rho 0.95.
- The mean size of the cross-group term relative to the within-group term grew from 0.045 at rho 0.10 to 0.454 at rho 0.95, and the mean excess output error of the within-group pick grew from 1.433 percent to 183.668 percent.
- In every correlated setting, about 0.567 of candidates had a negative cross-group term, meaning errors in different groups partly cancelled.

## Limits

- This is a toy illustration on synthetic Student-t weights and a made-up 4-factor activation model, not real model weights or activations, and not the paper's data.
- Only one synthetic layer and a single run were used, so the numbers show a pattern in this toy setting and say nothing about real models.
- It is not a test of the paper's method and does not reproduce or check any published result.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
