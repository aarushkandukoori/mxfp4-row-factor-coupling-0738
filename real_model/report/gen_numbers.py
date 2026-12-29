"""Write numbers.tex (LaTeX macros) from results/real_model/summary.json so every number in the PDF comes from the saved run.

Run from the repo root: python3 real_model/report/gen_numbers.py
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = json.load(open(os.path.join(ROOT, "results", "real_model", "summary.json")))
out = []


def m(name, val):
    out.append("\\newcommand{\\%s}{%s}" % (name, val))


for tag, s in (("A", "w4a16"), ("B", "w4a4")):
    x = S[s]
    r = x["pooled_heldout_sse_rel_to_rtn"]
    for k, nm in (("mbs", "Mbs"), ("diag", "Diag"), ("block32", "Blk"), ("dense", "Dense"), ("oracle", "Orc")):
        m("rel%s%s" % (nm, tag), "%.3f" % r[k])
    m("disBlk%s" % tag, "%.1f" % x["disagree_block32_vs_dense_pct"])
    m("disDiag%s" % tag, "%.1f" % x["disagree_diag_vs_dense_pct"])
    m("disMbs%s" % tag, "%.1f" % x["disagree_mbs_vs_dense_pct"])
    m("cutBlk%s" % tag, "%.1f" % x["dense_vs_block32_pooled_reduction_pct"])
    m("cutDiag%s" % tag, "%.1f" % x["dense_vs_diag_pooled_reduction_pct"])
    m("cutMbs%s" % tag, "%.1f" % x["dense_vs_mbs_pooled_reduction_pct"])
    m("blkVsDiag%s" % tag, "%.1f" % x["block32_vs_diag_pooled_reduction_pct"])
    m("extraBlk%s" % tag, "%.1f" % (100.0 * (r["block32"] / r["dense"] - 1.0)))
    pl = x["per_layer_dense_vs_block32"]
    m("medCut%s" % tag, "%.1f" % pl["median_pct"])
    m("minCut%s" % tag, "%.1f" % pl["min_pct"])
    m("maxCut%s" % tag, "%.1f" % pl["max_pct"])
    m("nLower%s" % tag, "%d" % pl["layers_dense_lower"])
    m("nLayers%s" % tag, "%d" % pl["layers"])
    m("chWin%s" % tag, "%.1f" % x["changed_rows_dense_lower_heldout_pct"])
    m("chCut%s" % tag, "%.1f" % x["changed_rows_pooled_reduction_pct"])
    m("gap%s" % tag, "%.1f" % x["share_of_oracle_gap_closed_by_dense_from_block32_pct"])
    m("Rmed%s" % tag, "%.2f" % x["R_median"])
    q = x["by_R_quartile"]
    m("qOneDis%s" % tag, "%.1f" % q[0]["disagree_pct"])
    m("qFourDis%s" % tag, "%.1f" % q[3]["disagree_pct"])
    m("qOneCut%s" % tag, "%.1f" % q[0]["heldout_reduction_pct"])
    m("qFourCut%s" % tag, "%.1f" % q[3]["heldout_reduction_pct"])
    bp = x["by_projection"]
    for p, nm in (("q_proj", "Q"), ("k_proj", "K"), ("v_proj", "V"), ("o_proj", "O"), ("gate_proj", "Gate"),
                  ("up_proj", "Up"), ("down_proj", "Down")):
        m("pd%s%s" % (nm, tag), "%.1f" % bp[p]["disagree_block32_pct"])
        m("pc%s%s" % (nm, tag), "%.1f" % bp[p]["dense_vs_block32_reduction_pct"])
    m("nRows%s" % tag, "{:,}".format(x["n_rows"]).replace(",", "{,}"))
    # down_proj without the two largest-gain layers
    downs = [p for p in x["per_layer"] if p["proj"] == "down_proj"]
    downs_sorted = sorted(downs, key=lambda p: -p["dense_vs_block32_reduction_pct"])
    m("downTopBlocks%s" % tag, " and ".join(str(p["block"]) for p in sorted(downs_sorted[:2], key=lambda p: p["block"])))
    m("downTopCuts%s" % tag, " and ".join("%.1f" % p["dense_vs_block32_reduction_pct"]
                                       for p in sorted(downs_sorted[:2], key=lambda p: p["block"])))
    import statistics
    m("downMed%s" % tag, "%.1f" % statistics.median(p["dense_vs_block32_reduction_pct"] for p in downs))

P = S.get("ppl", {})
for key, nm in (("w4a16/bf16", "pplBf"), ("w4a16/rtn", "pplRtnA"), ("w4a16/mbs", "pplMbsA"), ("w4a16/diag", "pplDiagA"),
                ("w4a16/block32", "pplBlkA"), ("w4a16/dense", "pplDenseA"), ("w4a4/rtn", "pplRtnB"),
                ("w4a4/mbs", "pplMbsB"), ("w4a4/diag", "pplDiagB"), ("w4a4/block32", "pplBlkB"), ("w4a4/dense", "pplDenseB")):
    m(nm, "%.2f" % P[key]["ppl"] if key in P else "n/a")
if "w4a16/bf16" in P:
    m("pplTokens", "{:,}".format(P["w4a16/bf16"]["tokens_scored"]).replace(",", "{,}"))
    m("pplWindows", "%d" % P["w4a16/bf16"]["windows"])

if all(k in P for k in ("w4a16/bf16", "w4a16/rtn", "w4a16/block32", "w4a16/dense")):
    g = P["w4a16/rtn"]["ppl"] - P["w4a16/bf16"]["ppl"]
    m("recDenseA", "%.0f" % (100 * (P["w4a16/rtn"]["ppl"] - P["w4a16/dense"]["ppl"]) / g))
    m("recBlkA", "%.0f" % (100 * (P["w4a16/rtn"]["ppl"] - P["w4a16/block32"]["ppl"]) / g))
m("rhoDisCutA", "%.2f" % S["w4a16"]["per_layer_spearman_disagree_vs_cut"])

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.tex"), "w") as f:
    f.write("\n".join(out) + "\n")
print("wrote %d macros" % len(out))
