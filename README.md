# Cross-group coupling in per-row MXFP4 macro factors

How much does scoring a shared per-row MXFP4 macro factor on the full dot product lower output error, compared with
cheaper rules that score each group on its own? This repo started as a toy on synthetic data and now has a first check on
a real model (Qwen3-0.6B).

Based on Zhao, Li et al., MacroFit: Hardware-Efficient Macro Scaling for MXFP4 Quantization (arXiv:2612.40738). The
method, candidate grid and scoring rules are theirs. This repo is an independent small-scale check. It does not use the
paper's code or data and does not reproduce its reported numbers.

Project page: https://aarushkandukoori.github.io/mxfp4-row-factor-coupling-0738/

## New - first results on a real model (Qwen3-0.6B)

The toy below uses synthetic data only. The `real_model/` folder checks the same question on a real model and measures how
much the output error goes down on held-out data.

- Model - Qwen3-0.6B, all 196 decoder linear layers, embeddings and LM head in BF16.
- Quantizer - group-32 MXFP4, even-rounded E8M0 scales, one macro factor per output row from the paper's grid 1 + j/16.
  `real_model/test_mxfp4.py` reproduces the worked example in Appendix C of the paper exactly.
- Calibration - 64 random 512-token windows of WikiText-2 train. Evaluation - WikiText-2 test (held out).
- Rules - MBS (weight error), Diagonal, Block-32 (within-group errors only), Dense (full dot product).

| result (weight-only unless noted) | value |
|---|---|
| Rows where Block-32 and Dense pick different factors | 75.7% |
| Held-out output error, Dense vs Block-32 (pooled) | 14.3% lower |
| Layers where Dense is lower on held-out data | 196 of 196 |
| Per-layer cut, median | 15.3% |
| Held-out output error, Dense vs Block-32, W4A4 | 14.0% lower |
| WikiText-2 test perplexity, BF16 / c = 1 / Block-32 / Dense | 20.95 / 26.49 / 23.99 / 22.72 |
| Same, W4A4 with MBS-static activations, c = 1 / Block-32 / Dense | 32.73 / 29.36 / 27.70 |

Initial results - one model, one calibration draw, inputs to each layer from the BF16 model, token-level perplexity.
Write-up: `docs/real_model_report.pdf`. Page: https://aarushkandukoori.github.io/mxfp4-row-factor-coupling-0738/

Run it (Apple silicon or CUDA, about 3 GB of memory; the selection step took about 6 minutes and each perplexity run
3 to 7 minutes on a laptop GPU):

    pip install torch transformers datasets numpy matplotlib
    cd real_model
    python3 test_mxfp4.py
    python3 run_real.py select --out ../runs
    python3 run_real.py ppl --out ../runs
    cd .. && python3 real_model/analyze.py --runs runs --out results/real_model

## Earlier - toy on synthetic data

### Run the toy

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

### What the toy showed (synthetic data, one toy setup)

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

### Limits of the toy

- This is a toy illustration on synthetic Student-t weights and a made-up 4-factor activation model, not real model weights or activations, and not the paper's data.
- Only one synthetic layer and a single run were used, so the numbers show a pattern in this toy setting and say nothing about real models.
- It is not a test of the paper's method and does not reproduce or check any published result.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
