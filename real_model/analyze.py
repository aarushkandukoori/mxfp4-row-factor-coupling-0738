"""Summarize the saved per-row losses into the numbers and figures in the write-up.

Run: python3 real_model/analyze.py --runs <folder with w4a16/, w4a4/, ppl.json> --out results/real_model
"""

import argparse
import glob
import json
import os

import numpy as np

RULES = [("mbs", "LW", "MBS (weight error)"), ("diag", "Ldiag", "Diagonal"),
         ("block32", "L32", "Block-32 (within-group)"), ("dense", "Ldense", "Dense (full dot product)")]
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# Okabe-Ito colorblind-safe palette
OI = ["#E69F00", "#56B4E9", "#009E73", "#000000", "#0072B2", "#D55E00", "#CC79A7", "#999999"]


def load_setting(d):
    layers = []
    for f in sorted(glob.glob(os.path.join(d, "L*_*.npz"))):
        name = os.path.basename(f)[:-4]
        block = int(name[1:3])
        proj = name[4:]
        z = np.load(f)
        picks = {r: np.argmin(z[k], axis=0) for r, k, _ in RULES}
        T = z["Ttest"]
        rows = np.arange(T.shape[1])
        sse = {r: T[picks[r], rows] for r, _, _ in RULES}
        sse["rtn"] = T[0]
        sse["oracle"] = T.min(axis=0)
        layers.append({"block": block, "proj": proj, "picks": picks, "sse": sse, "ref": z["ref"],
                       "L32": z["L32"], "Ldense": z["Ldense"], "Ldiag": z["Ldiag"]})
    return layers


def pct(a, b):
    """percent reduction of a relative to b"""
    return 100.0 * (1.0 - a / b)


def summarize(layers):
    out = {}
    tot = {k: sum(l["sse"][k].sum() for l in layers) for k in ["rtn", "mbs", "diag", "block32", "dense", "oracle"]}
    ref = sum(l["ref"].sum() for l in layers)
    n_rows = sum(len(l["ref"]) for l in layers)
    out["n_layers"] = len(layers)
    out["n_rows"] = int(n_rows)
    out["pooled_heldout_sse_rel_to_rtn"] = {k: tot[k] / tot["rtn"] for k in tot}
    out["pooled_relative_output_mse"] = {k: tot[k] / ref for k in tot}
    out["dense_vs_block32_pooled_reduction_pct"] = pct(tot["dense"], tot["block32"])
    out["dense_vs_diag_pooled_reduction_pct"] = pct(tot["dense"], tot["diag"])
    out["block32_vs_diag_pooled_reduction_pct"] = pct(tot["block32"], tot["diag"])
    out["dense_vs_mbs_pooled_reduction_pct"] = pct(tot["dense"], tot["mbs"])
    out["share_of_oracle_gap_closed_by_dense_from_block32_pct"] = \
        100.0 * (tot["block32"] - tot["dense"]) / (tot["block32"] - tot["oracle"])
    # disagreement with Dense
    for r in ["mbs", "diag", "block32"]:
        n = sum(int((l["picks"][r] != l["picks"]["dense"]).sum()) for l in layers)
        out["disagree_%s_vs_dense_pct" % r] = 100.0 * n / n_rows
    # changed rows: Dense vs Block-32
    ch_win = ch_n = 0
    ch_sse_b = ch_sse_d = 0.0
    for l in layers:
        m = l["picks"]["block32"] != l["picks"]["dense"]
        ch_n += int(m.sum())
        ch_win += int((l["sse"]["dense"][m] < l["sse"]["block32"][m]).sum())
        ch_sse_b += l["sse"]["block32"][m].sum()
        ch_sse_d += l["sse"]["dense"][m].sum()
    out["changed_rows"] = ch_n
    out["changed_rows_dense_lower_heldout_pct"] = 100.0 * ch_win / max(ch_n, 1)
    out["changed_rows_pooled_reduction_pct"] = pct(ch_sse_d, ch_sse_b)
    # per layer
    per = []
    for l in layers:
        d = l["sse"]
        per.append({"block": l["block"], "proj": l["proj"], "rows": int(len(l["ref"])),
                    "disagree_block32_pct": 100.0 * float((l["picks"]["block32"] != l["picks"]["dense"]).mean()),
                    "rel_out_mse": {k: float(d[k].sum() / l["ref"].sum()) for k in d},
                    "dense_vs_block32_reduction_pct": float(pct(d["dense"].sum(), d["block32"].sum()))})
    out["per_layer"] = per
    red = np.array([p["dense_vs_block32_reduction_pct"] for p in per])
    out["per_layer_dense_vs_block32"] = {"median_pct": float(np.median(red)), "min_pct": float(red.min()),
                                         "max_pct": float(red.max()),
                                         "layers_dense_lower": int((red > 0).sum()), "layers": int(len(red))}
    dis = np.array([p["disagree_block32_pct"] for p in per])
    rank = lambda v: np.argsort(np.argsort(v))
    out["per_layer_spearman_disagree_vs_cut"] = float(np.corrcoef(rank(dis), rank(red))[0, 1])
    out["per_layer_pearson_disagree_vs_cut"] = float(np.corrcoef(dis, red)[0, 1])
    by = {}
    for p in PROJ:
        sub = [l for l in layers if l["proj"] == p]
        if not sub:
            continue
        b = sum(l["sse"]["block32"].sum() for l in sub)
        dd = sum(l["sse"]["dense"].sum() for l in sub)
        nr = sum(len(l["ref"]) for l in sub)
        dis = sum(int((l["picks"]["block32"] != l["picks"]["dense"]).sum()) for l in sub)
        by[p] = {"disagree_block32_pct": 100.0 * dis / nr, "dense_vs_block32_reduction_pct": float(pct(dd, b))}
    out["by_projection"] = by
    # paper's sensitivity ratio R_r = Var_c[cross] / Var_c[diag loss], and the gain by quartile
    R, gain_b, gain_d, sw = [], [], [], []
    for l in layers:
        cross = l["Ldense"] - l["L32"]
        r = cross.var(axis=0) / np.maximum(l["Ldiag"].var(axis=0), 1e-30)
        R.append(r)
        gain_b.append(l["sse"]["block32"])
        gain_d.append(l["sse"]["dense"])
        sw.append(l["picks"]["block32"] != l["picks"]["dense"])
    R = np.concatenate(R)
    gb = np.concatenate(gain_b)
    gd = np.concatenate(gain_d)
    sw = np.concatenate(sw)
    qs = np.quantile(R, [0.25, 0.5, 0.75])
    out["R_median"] = float(qs[1])
    quart = []
    edges = [-np.inf, qs[0], qs[1], qs[2], np.inf]
    for i in range(4):
        m = (R > edges[i]) & (R <= edges[i + 1])
        quart.append({"quartile": i + 1, "rows": int(m.sum()), "disagree_pct": 100.0 * float(sw[m].mean()),
                      "heldout_reduction_pct": float(pct(gd[m].sum(), gb[m].sum()))})
    out["by_R_quartile"] = quart
    return out


def figures(summ, ppl, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(figdir, exist_ok=True)
    settings = [s for s in ["w4a16", "w4a4"] if s in summ]
    label = {"w4a16": "weight-only (W4A16)", "w4a4": "W4A4 (MBS-static activations)"}

    # Fig 1: pooled held-out output error relative to c = 1
    keys = ["mbs", "diag", "block32", "dense", "oracle"]
    names = ["MBS", "Diagonal", "Block-32", "Dense", "Held-out\nbest (oracle)"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.38
    for i, s in enumerate(settings):
        v = [summ[s]["pooled_heldout_sse_rel_to_rtn"][k] for k in keys]
        x = np.arange(len(keys)) + (i - (len(settings) - 1) / 2) * w
        bars = ax.bar(x, v, w, color=[OI[4], OI[0]][i], label=label[s])
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 0.01, "%.3f" % vv, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(names)
    ax.set_ylabel("held-out output error\n(relative to c = 1 for every row)")
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig1_pooled_error.png"), dpi=200)
    plt.close(fig)

    # Fig 2: disagreement vs output-error reduction, per layer (main setting)
    s = settings[0]
    fig, axs = plt.subplots(1, len(settings), figsize=(6.6, 3.0), sharey=True, squeeze=False)
    for j, s in enumerate(settings):
        ax = axs[0, j]
        for k, p in enumerate(PROJ):
            pts = [q for q in summ[s]["per_layer"] if q["proj"] == p]
            ax.scatter([q["disagree_block32_pct"] for q in pts], [q["dense_vs_block32_reduction_pct"] for q in pts],
                       s=12, color=OI[k], label=p.replace("_proj", ""), alpha=0.85)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("rows where Block-32 and Dense\npick different factors (%)")
        ax.set_title(label[s], fontsize=9)
    axs[0, 0].set_ylabel("held-out output error cut\nby Dense vs Block-32 (%)")
    axs[0, -1].legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig2_disagree_vs_gain.png"), dpi=200)
    plt.close(fig)

    # Fig 3: per-block reduction for each projection (main setting)
    s = settings[0]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for k, p in enumerate(PROJ):
        pts = sorted([q for q in summ[s]["per_layer"] if q["proj"] == p], key=lambda q: q["block"])
        ax.plot([q["block"] for q in pts], [q["dense_vs_block32_reduction_pct"] for q in pts], marker="o", ms=2.5,
                lw=1, color=OI[k], label=p.replace("_proj", ""))
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("decoder block")
    ax.set_ylabel("output error cut by\nDense vs Block-32 (%)")
    ax.set_title(label[s], fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig3_per_block.png"), dpi=200)
    plt.close(fig)

    # Fig 4: perplexity
    if ppl:
        fig, ax = plt.subplots(figsize=(6.4, 2.9))
        rules = ["rtn", "mbs", "diag", "block32", "dense"]
        nm = ["c = 1", "MBS", "Diagonal", "Block-32", "Dense"]
        for i, s in enumerate(settings):
            v = [ppl.get("%s/%s" % (s, r), {}).get("ppl", np.nan) for r in rules]
            x = np.arange(len(rules)) + (i - (len(settings) - 1) / 2) * w
            ax.bar(x, v, w, color=[OI[4], OI[0]][i], label=label[s])
            for xx, vv in zip(x, v):
                ax.text(xx, vv + 0.05, "%.2f" % vv, ha="center", va="bottom", fontsize=7)
        if "w4a16/bf16" in ppl:
            ax.axhline(ppl["w4a16/bf16"]["ppl"], color="0.3", ls="--", lw=1,
                       label="BF16 (%.2f)" % ppl["w4a16/bf16"]["ppl"])
        ax.set_xticks(np.arange(len(rules)))
        ax.set_xticklabels(nm)
        allv = [r["ppl"] for r in ppl.values()]
        ax.set_ylim(min(allv) * 0.95, max(allv) * 1.04)
        ax.set_ylabel("WikiText-2 test perplexity\n(token level, lower is better)")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "fig4_ppl.png"), dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    summ = {}
    for s in ["w4a16", "w4a4"]:
        d = os.path.join(a.runs, s)
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*.npz")):
            summ[s] = summarize(load_setting(d))
    pp = os.path.join(a.runs, "ppl.json")
    ppl = json.load(open(pp)) if os.path.exists(pp) else {}
    meta = os.path.join(a.runs, "select_meta.json")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"meta": json.load(open(meta)) if os.path.exists(meta) else {}, "ppl": ppl, **summ}, f, indent=1)
    figures(summ, ppl, a.out)
    for s in summ:
        x = summ[s]
        print("[%s] layers %d, rows %d" % (s, x["n_layers"], x["n_rows"]))
        print("  rows where Block-32 != Dense: %.1f%%   Diagonal != Dense: %.1f%%   MBS != Dense: %.1f%%" % (
            x["disagree_block32_vs_dense_pct"], x["disagree_diag_vs_dense_pct"], x["disagree_mbs_vs_dense_pct"]))
        print("  held-out output error, Dense vs Block-32: %.2f%% lower (pooled)" % x["dense_vs_block32_pooled_reduction_pct"])
        print("  held-out output error, Dense vs Diagonal: %.2f%% lower (pooled)" % x["dense_vs_diag_pooled_reduction_pct"])
        print("  per layer, Dense vs Block-32: median %.2f%%, lower in %d of %d layers" % (
            x["per_layer_dense_vs_block32"]["median_pct"], x["per_layer_dense_vs_block32"]["layers_dense_lower"],
            x["per_layer_dense_vs_block32"]["layers"]))
        print("  changed rows: Dense lower on held-out in %.1f%%, pooled cut %.2f%%" % (
            x["changed_rows_dense_lower_heldout_pct"], x["changed_rows_pooled_reduction_pct"]))
    for k, v in sorted(ppl.items()):
        print("  ppl %-14s %.3f" % (k, v["ppl"]))
