"""Insert the 'Real model' section into docs/index.html, with numbers read from results/real_model/summary.json.

Run from the repo root: python3 real_model/report/make_page_section.py
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = json.load(open(os.path.join(ROOT, "results", "real_model", "summary.json")))
A, B, P = S["w4a16"], S["w4a4"], S["ppl"]
START, END = "<!-- real-model:start -->", "<!-- real-model:end -->"


def f1(v):
    return "%.1f" % v


def ppl(k):
    return "%.2f" % P[k]["ppl"] if k in P else "n/a"


rows = "".join(
    "<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
        nm, ppl("w4a16/bf16") if s == "w4a16" else "-", ppl(s + "/rtn"), ppl(s + "/mbs"), ppl(s + "/diag"),
        ppl(s + "/block32") + "</td><td><b>" + ppl(s + "/dense") + "</b>")
    for s, nm in (("w4a16", "weight-only (W4A16)"), ("w4a4", "W4A4, MBS-static activations")))

html = f"""{START}
<h2>New - first results on a real model (Qwen3-0.6B)</h2>
<p>The toy further down uses synthetic data only. This section checks the same question on a real model and measures what
matters in the end, how much the <em>output</em> error goes down. Setup - Qwen3-0.6B, group-32 MXFP4 with even-rounded E8M0 scales, one macro factor per
output row from the paper's grid {{1 + j/16}}, calibration on 64 random 512-token windows of WikiText-2 train, and every number
below measured on WikiText-2 test (held out). Four rules pick the factor - MBS (weight error), Diagonal, Block-32 (within-group
errors only) and Dense (the full dot product, so group errors can add or cancel). The quantizer reproduces the worked example
in Appendix C of the paper exactly (unit test in <code>real_model/test_mxfp4.py</code>).</p>
<table>
<tr><td>Rows where Block-32 and Dense pick different factors (weight-only)</td><td>{f1(A['disagree_block32_vs_dense_pct'])}%</td></tr>
<tr><td>Held-out output error, Dense vs Block-32, pooled (weight-only)</td><td>{f1(A['dense_vs_block32_pooled_reduction_pct'])}% lower</td></tr>
<tr><td>Layers where Dense has lower held-out output error than Block-32</td><td>{A['per_layer_dense_vs_block32']['layers_dense_lower']} of {A['per_layer_dense_vs_block32']['layers']}</td></tr>
<tr><td>Per-layer cut, median (range)</td><td>{f1(A['per_layer_dense_vs_block32']['median_pct'])}% ({f1(A['per_layer_dense_vs_block32']['min_pct'])}% to {f1(A['per_layer_dense_vs_block32']['max_pct'])}%)</td></tr>
<tr><td>Held-out output error, Dense vs Block-32, pooled (W4A4)</td><td>{f1(B['dense_vs_block32_pooled_reduction_pct'])}% lower</td></tr>
</table>
<p><img src="real/fig1_pooled_error.png" alt="Held-out output error of each rule relative to plain MXFP4"></p>
<p>WikiText-2 test perplexity (token level, 2048-token windows, one run each, lower is better):</p>
<table><tr><td></td><td>BF16</td><td>c = 1</td><td>MBS</td><td>Diagonal</td><td>Block-32</td><td>Dense</td></tr>{rows}</table>
<p><img src="real/fig2_disagree_vs_gain.png" alt="Per layer, disagreement rate against output error cut"></p>
<p>Layers where Block-32 and Dense disagree more tend to gain more (rank correlation {"%.2f" % A['per_layer_spearman_disagree_vs_cut']}
across layers), but the disagreement rate alone is a weak predictor of the gain. Two down projections (blocks
{", ".join(str(p['block']) for p in sorted(sorted([p for p in A['per_layer'] if p['proj'] == 'down_proj'], key=lambda p: -p['dense_vs_block32_reduction_pct'])[:2], key=lambda p: p['block']))})
gain about half their error, while the typical down projection gains the least.</p>
<p><video controls preload="metadata" src="real-model-demo.mp4" width="640"></video><br>
A 46-second narrated animation of the main figure.</p>
<p><a href="real_model_report.pdf">Write-up of these initial results (PDF)</a></p>
<p class="note">Initial results - one small model, one calibration draw, inputs to each layer taken from the BF16 model, token-level
perplexity only. Not yet checked - more models and seeds, the W4A4 reference forward pass used in the paper, and downstream tasks.
Reproduce with <code>python3 real_model/run_real.py select --out runs</code>, then <code>ppl</code>, then
<code>real_model/analyze.py</code>.</p>
<h2>Earlier - toy on synthetic data</h2>
{END}
"""

p = os.path.join(ROOT, "docs", "index.html")
s = open(p).read()
if START in s:
    a, b = s.index(START), s.index(END) + len(END)
    s = s[:a] + html.strip() + s[b:]
else:
    anchor = "<h2>What the demo does</h2>"
    s = s.replace(anchor, html.strip() + "\n" + anchor, 1)
open(p, "w").write(s)
print("page updated")
