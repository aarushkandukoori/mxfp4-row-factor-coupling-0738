"""Real-model check: does scoring the shared row factor on the full dot product lower OUTPUT error?

Model Qwen3-0.6B, calibration on WikiText-2 train, evaluation on WikiText-2 test (held out).
Four rules pick one macro factor per output row from C = {1 + j/16}, as in MacroFit (arXiv:2612.40738):
  MBS       - smallest squared weight error (H = I)
  Diagonal  - e^T diag(H) e        (channel energies only)
  Block-32  - sum over MXFP4 groups of e_g^T H_gg e_g   (within-group errors only)
  Dense     - e^T H e              (full dot product, cross-group terms included)
H is the Gram matrix of the layer inputs on calibration tokens. Inputs come from the BF16 model
(no upstream quantization), so each layer is scored on the same inputs for every rule.

Stage "select": collects H on calibration tokens and H_test on held-out tokens, scores all 16
candidates per row under every rule, and saves the per-row, per-candidate losses.
Stage "ppl": quantizes every decoder linear layer with the factors a rule picked and measures
held-out WikiText-2 test perplexity (token level, 2048-token windows, embeddings and LM head in BF16).

Settings: w4a16 = weight-only MXFP4 (H from BF16 inputs); w4a4 = weights and activations in MXFP4
(H from MBS-static quantized inputs, the activation path used in the paper).
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from mxfp4 import CANDIDATES, GROUP, quantize_act, quantize_rows

MODEL = "Qwen/Qwen3-0.6B"
LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
# which hooked input feeds each linear
INPUT_OF = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in",
            "self_attn.o_proj": "o_in", "mlp.gate_proj": "mlp_in", "mlp.up_proj": "mlp_in",
            "mlp.down_proj": "down_in"}
HOOK_AT = {"attn_in": "self_attn.q_proj", "o_in": "self_attn.o_proj", "mlp_in": "mlp.gate_proj",
           "down_in": "mlp.down_proj"}
RULES = ["mbs", "diag", "block32", "dense"]
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class StopForward(Exception):
    pass


def get(module, path):
    for p in path.split("."):
        module = getattr(module, p)
    return module


def load_model():
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    return m.to(DEV).eval()


def load_tokens():
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train = tok("\n\n".join(ds["train"]["text"]), return_tensors="pt").input_ids[0]
    test = tok("\n\n".join(ds["test"]["text"]), return_tensors="pt").input_ids[0]
    return train, test


def calib_windows(train, n, seqlen, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = rng.randint(0, len(train) - seqlen - 1)
        out.append(train[s:s + seqlen])
    return out


def test_windows(test, n, seqlen):
    return [test[i * seqlen:(i + 1) * seqlen] for i in range(n)]


@torch.no_grad()
def collect(model, windows, blocks, settings):
    """Accumulate H = X^T X (fp32) for the hooked inputs of the given blocks."""
    layers = model.model.layers
    H = {}
    handles = []
    last = max(blocks)

    def make_hook(b, key):
        def hook(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            for s in settings:
                xs = quantize_act(x) if s == "w4a4" else x
                k = (s, b, key)
                if k not in H:
                    H[k] = torch.zeros(x.shape[1], x.shape[1], device=DEV)
                H[k].addmm_(xs.T, xs)
            if b == last and key == "down_in":
                raise StopForward()
        return hook

    for b in blocks:
        for key, path in HOOK_AT.items():
            handles.append(get(layers[b], path).register_forward_pre_hook(make_hook(b, key)))
    try:
        for w in windows:
            try:
                model(w.reshape(1, -1).to(DEV))
            except StopForward:
                pass
    finally:
        for h in handles:
            h.remove()
    return H


@torch.no_grad()
def score_linear(W, Hc, Ht):
    """Losses of all 16 candidates for every row. Returns dict of (16, m) arrays."""
    m, d = W.shape
    G = d // GROUP
    diag = torch.diagonal(Hc)
    blocks = torch.stack([Hc[g * GROUP:(g + 1) * GROUP, g * GROUP:(g + 1) * GROUP] for g in range(G)])
    out = {k: torch.zeros(16, m) for k in ["LW", "Ldiag", "L32", "Ldense", "Ttest"]}
    for j, c in enumerate(CANDIDATES):
        E = quantize_rows(W, c) - W
        out["LW"][j] = (E * E).sum(1).cpu()
        out["Ldiag"][j] = (E * E * diag).sum(1).cpu()
        Eg = E.reshape(m, G, GROUP)
        out["L32"][j] = torch.einsum("mgi,gij,mgj->m", Eg, blocks, Eg).cpu()
        out["Ldense"][j] = ((E @ Hc) * E).sum(1).cpu()
        out["Ttest"][j] = ((E @ Ht) * E).sum(1).cpu()
    res = {k: v.numpy().astype(np.float64) for k, v in out.items()}
    res["ref"] = ((W @ Ht) * W).sum(1).cpu().numpy().astype(np.float64)
    return res


def stage_select(a):
    t0 = time.time()
    torch.manual_seed(0)
    train, test = load_tokens()
    cal = calib_windows(train, a.ncal, a.seqlen)
    held = test_windows(test, a.ntest, a.seqlen)
    model = load_model()
    n_layers = len(model.model.layers)
    settings = a.settings.split(",")
    for s in settings:
        os.makedirs(os.path.join(a.out, s), exist_ok=True)
    for start in range(0, n_layers, a.blocks_per_pass):
        blocks = list(range(start, min(start + a.blocks_per_pass, n_layers)))
        todo = [b for b in blocks if not all(
            os.path.exists(os.path.join(a.out, s, "L%02d_%s.npz" % (b, LINEARS[-1].split(".")[1]))) for s in settings)]
        if not todo:
            continue
        Hc = collect(model, cal, todo, settings)
        Ht = collect(model, held, todo, settings)
        for s in settings:
            for b in todo:
                for name in LINEARS:
                    W = get(model.model.layers[b], name).weight.float()
                    key = INPUT_OF[name]
                    r = score_linear(W, Hc[(s, b, key)], Ht[(s, b, key)])
                    np.savez(os.path.join(a.out, s, "L%02d_%s.npz" % (b, name.split(".")[1])), **r)
        del Hc, Ht
        if DEV.type == "mps":
            torch.mps.empty_cache()
        print("blocks %s done, %.0f s" % (todo, time.time() - t0), flush=True)
    meta = {"model": MODEL, "calib": "WikiText-2 train, %d random windows of %d tokens (seed 0)" % (a.ncal, a.seqlen),
            "heldout": "WikiText-2 test, first %d windows of %d tokens" % (a.ntest, a.seqlen),
            "settings": settings, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "select_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def picks_for(arr):
    """First minimizer in ascending grid order, per row (numpy argmin returns the first)."""
    return np.argmin(arr, axis=0)


RULE_KEY = {"mbs": "LW", "diag": "Ldiag", "block32": "L32", "dense": "Ldense"}


@torch.no_grad()
def eval_ppl(model, test, seqlen, act_quant):
    handles = []
    if act_quant:
        def hook(mod, args):
            x = args[0]
            return (quantize_act(x).to(x.dtype),) + tuple(args[1:])
        for layer in model.model.layers:
            for name in LINEARS:
                handles.append(get(layer, name).register_forward_pre_hook(hook))
    n = len(test) // seqlen
    nll, cnt = 0.0, 0
    try:
        for i in range(n):
            ids = test[i * seqlen:(i + 1) * seqlen].reshape(1, -1).to(DEV)
            h = model.model(ids).last_hidden_state[0]
            for s in range(0, seqlen - 1, 512):
                e = min(s + 512, seqlen - 1)
                logits = model.lm_head(h[s:e]).float()
                nll += torch.nn.functional.cross_entropy(logits, ids[0, s + 1:e + 1], reduction="sum").item()
                cnt += e - s
    finally:
        for hd in handles:
            hd.remove()
    return math.exp(nll / cnt), n, cnt


@torch.no_grad()
def apply_rule(model, sel_dir, rule):
    for b, layer in enumerate(model.model.layers):
        for name in LINEARS:
            mod = get(layer, name)
            W = mod.weight.float()
            if rule == "rtn":
                Wq = quantize_rows(W, 1.0)
            else:
                z = np.load(os.path.join(sel_dir, "L%02d_%s.npz" % (b, name.split(".")[1])))
                c = torch.tensor([CANDIDATES[k] for k in picks_for(z[RULE_KEY[rule]])], device=DEV)
                Wq = quantize_rows(W, c)
            mod.weight.copy_(Wq.to(mod.weight.dtype))


def stage_ppl(a):
    _, test = load_tokens()
    out_path = os.path.join(a.out, "ppl.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for s in a.settings.split(","):
        rules = ["bf16", "rtn"] + RULES if s == "w4a16" else ["rtn"] + RULES
        for rule in rules:
            key = "%s/%s" % (s, rule)
            if key in res:
                continue
            t0 = time.time()
            model = load_model()
            if rule != "bf16":
                apply_rule(model, os.path.join(a.out, s), rule)
            ppl, n, cnt = eval_ppl(model, test, a.ppl_seqlen, act_quant=(s == "w4a4"))
            res[key] = {"ppl": ppl, "windows": n, "tokens_scored": cnt, "seconds": round(time.time() - t0, 1)}
            print(key, res[key], flush=True)
            with open(out_path, "w") as f:
                json.dump(res, f, indent=1)
            del model
            if DEV.type == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "ppl"])
    p.add_argument("--out", required=True)
    p.add_argument("--settings", default="w4a16,w4a4")
    p.add_argument("--ncal", type=int, default=64)
    p.add_argument("--ntest", type=int, default=64)
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--ppl-seqlen", type=int, default=2048)
    p.add_argument("--blocks-per-pass", type=int, default=4)
    a = p.parse_args()
    stage_select(a) if a.stage == "select" else stage_ppl(a)
