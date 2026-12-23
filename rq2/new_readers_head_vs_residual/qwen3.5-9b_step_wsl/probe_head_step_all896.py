"""Early-warning curve: how early, before GPT writes its final answer, can Llama's heads / residual stream tell that
GPT will end wrong? Saves a plot to experiments/outputs/.

Read positions (one Llama forward per problem over question + all steps; causal, so reading at a position never sees
later text). With n parsed steps, at progress f the probe reads the last token of the first s steps:
  s = floor(f * n), capped at n - 1 for f < 1    -> never includes the final step (the one holding the answer)
  f = 0      -> s = 0: question only (end of the chat prompt)
  "answer"   -> s = n: whole trajectory, answer included (= probe_heads.py / train_probe.py read position)
The read token is the last token that lies entirely inside the first s steps, so no later character leaks in.

Per progress point, 5-fold CV AUROC (same folds at every point) for:
  heads top-K  : top-K heads concatenated; heads ranked inside each training fold (as probe_heads.py, no leakage)
  heads rand-K : K random heads (control), AUROC averaged over --n_rand random head sets
  resid        : whole-layer residual stream; the layer is picked inside each training fold the same way
  length       : baseline on [log(1 + read-token index), log(1 + steps seen)] only -- what the prefix length alone
                 tells about the label (wrong trajectories tend to be longer). Tokenizer only, no GPU.
Each point gets a 95% CI from --n_boot resamples of problems over the out-of-fold scores (the same
resamples for every curve and point; for rand-K the CI is of the draw-averaged AUROC).
Features come from one forward pass and are cached in <out_dir>/head_step_feats.npz, so re-running only redoes the
CPU part. --recompute forces the GPU pass.

Usage (from gpt51_crv/):
  CUDA_VISIBLE_DEVICES=1 python -m experiments.probe_head_step out/fresh_gpt-5.1_none
  CUDA_VISIBLE_DEVICES=1 python -m experiments.probe_head_step out/fresh_gpt-5.1_none --K 20 --recompute
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from train_probe import clf

N_LAYERS, N_HEADS, HEAD_DIM = 8, 16, 256  # Qwen3.5-9B full-attention layers (kept for reference)
GDN_HEADS, GDN_DIM = 32, 128  # Gated DeltaNet layers: 32 value heads x 128, zero-padded to HEAD_DIM
N_ALL = 8 * N_HEADS + 24 * GDN_HEADS  # 896 heads: attention + DeltaNet, in layer order
CACHE = "head_step_feats_all896.npz"
N_RESID = 32  # residual stream read at the output of every decoder layer (linear-attention layers included)
MODEL = "Qwen/Qwen3.5-9B"
FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # pre-answer points; the answer point is added after
OUT = Path(__file__).parent / "outputs"
SELECTED = []  # top-K head indices chosen in each training fold (filled by curve_point)
CURVES = ["heads top-K", "heads rand-K", "resid", "length"]


def n_seen(f, n):
    """Steps visible at progress f (f = None means the answer point)."""
    return n if f is None else min(int(f * n), n - 1)


def read_positions(tok, e):
    """Token ids of the problem's text and the read-token index at each of the P points (None if no steps)."""
    steps = e["step_expressions"]
    if not steps:
        return None, None, None
    n = len(steps)
    text = steps[-1]["formatted_assistant_content_after"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    ends = enc["offset_mapping"][0][:, 1]
    # char end of the first s steps; s = 0 -> end of the chat prompt
    char_end = [len(steps[0]["formatted_assistant_content_before"])] + \
               [len(st["formatted_assistant_content_after"]) for st in steps]
    seen = [n_seen(f, n) for f in FRACS + [None]]
    pos = [int((ends <= char_end[s]).nonzero()[-1, 0]) for s in seen]
    return enc, pos, seen


def length_feats(d):
    """[P, problems, 2] = log(1 + read-token index), log(1 + steps seen); ids in load_crv order (tokenizer only)."""
    from transformers import AutoTokenizer
    from extract.gen_traj import load_crv

    tok = AutoTokenizer.from_pretrained(MODEL)
    L, ids = [], []
    for e in load_crv(d):
        _, pos, seen = read_positions(tok, e)
        if pos is None:
            continue
        L.append(np.log1p(np.stack([pos, seen], 1)))
        ids.append(e["expression_id"])
    return np.stack(L, 1).astype(np.float32), np.array(ids)


def extract_feats(d):
    """heads [P, problems, 8, 16, 256] and resid [P, problems, 32, 4096] (float16), y, ids. P = len(FRACS) + 1."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from extract.gen_traj import load_crv

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    grab, keep, read_pos = {}, {}, {}
    base = model.model
    dec = base.layers if hasattr(base, "layers") else base.language_model.layers
    norm = base.norm if hasattr(base, "norm") else base.language_model.norm
    kinds = ["attn" if hasattr(layer, "self_attn") else "gdn" for layer in dec]
    assert kinds.count("attn") == N_LAYERS and len(dec) == N_RESID, kinds
    print("layer kinds:", kinds, flush=True)
    for i, layer in enumerate(dec):  # o_proj / out_proj input = all heads' outputs side by side
        proj = layer.self_attn.o_proj if kinds[i] == "attn" else layer.linear_attn.out_proj
        proj.register_forward_pre_hook(lambda m, args, i=i: grab.__setitem__(i, args[0][0, read_pos["t"]]))
    head_layer = np.array(sum(([i] * (N_HEADS if k == "attn" else GDN_HEADS) for i, k in enumerate(kinds)), []))
    head_kind = np.array(sum(([k == "gdn"] * (N_HEADS if k == "attn" else GDN_HEADS) for i, k in enumerate(kinds)), []), int)
    # residual stream = output of each decoder layer, read only at the read positions (output_hidden_states would
    # keep all 33 x tokens x 4096 states on the GPU; too much next to the 17 GB of weights on a 24 GB card)
    def _save(l):
        return lambda m, a, o: keep.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, read_pos["t"]])
    for l in range(N_RESID - 1):
        dec[l].register_forward_hook(_save(l))
    norm.register_forward_hook(_save(N_RESID - 1))  # hidden_states[-1] in HF is the normed output of the last layer

    wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(Path(d) / "raw.jsonl"))}
    heads, resid, y, ids = [], [], [], []
    for e in load_crv(d):
        enc, pos, _ = read_positions(tok, e)
        if pos is None:
            continue
        n = len(e["step_expressions"])
        read_pos["t"] = torch.tensor(pos).cuda()
        with torch.no_grad():
            base(enc["input_ids"].cuda(), use_cache=False)  # skip lm_head
        per_layer = []
        for i, k in enumerate(kinds):
            g = grab[i]  # [P, 4096]
            if k == "attn":
                per_layer.append(g.view(len(pos), N_HEADS, HEAD_DIM))
            else:
                per_layer.append(torch.nn.functional.pad(g.view(len(pos), GDN_HEADS, GDN_DIM), (0, HEAD_DIM - GDN_DIM)))
        heads.append(torch.cat(per_layer, 1).half().cpu())  # [P, 896, 256]
        resid.append(torch.stack([keep[l] for l in range(N_RESID)], 1).half().cpu())  # [P, 32, 4096]
        y.append(wrong[e["expression_id"]])
        ids.append(e["expression_id"])
        print(f"expr {e['expression_id']}: {enc['input_ids'].shape[1]} tokens, {n} steps", flush=True)
        grab.clear(); keep.clear()
    return (torch.stack(heads, 1).numpy(), torch.stack(resid, 1).numpy(), np.array(y, int), np.array(ids),
            head_layer, head_kind)


def rank_on_half(X_list, y):
    """Indices best-first: fit each feature block on one half of y, AUROC on the other half."""
    tr, te = next(StratifiedKFold(2, shuffle=True, random_state=0).split(y, y))
    auc = [roc_auc_score(y[te], clf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for X in X_list]
    return np.argsort(auc)[::-1]


def fit_predict(Xtr, ytr, Xte):
    return clf().fit(Xtr.reshape(len(Xtr), -1), ytr).predict_proba(Xte.reshape(len(Xte), -1))[:, 1]


def curve_point(H, R, Lf, y, folds, K, n_rand, rng):
    """Out-of-fold P(wrong) at one read position, per curve [draws, problems] (draws = n_rand for rand-K, else 1).
    H: [problems, 1024, 128], R: [problems, 32, 4096], Lf: [problems, 2]."""
    s = {k: np.zeros((n_rand if k == "heads rand-K" else 1, len(y))) for k in CURVES}
    for tr, te in folds:
        Htr, Rtr = H[tr], R[tr]
        top = rank_on_half([Htr[:, j] for j in range(H.shape[1])], y[tr])[:K]
        SELECTED.append(top)
        best_l = rank_on_half([Rtr[:, l] for l in range(R.shape[1])], y[tr])[0]
        s["heads top-K"][0, te] = fit_predict(Htr[:, top], y[tr], H[te][:, top])
        for j in range(n_rand):  # a fresh random head set per draw (and per fold)
            rand = rng.choice(H.shape[1], K, replace=False)
            s["heads rand-K"][j, te] = fit_predict(Htr[:, rand], y[tr], H[te][:, rand])
        s["resid"][0, te] = fit_predict(Rtr[:, best_l], y[tr], R[te][:, best_l])
        s["length"][0, te] = fit_predict(Lf[tr], y[tr], Lf[te])
    return s


def auc_ci(S, y, boot):
    """S: [draws, problems] out-of-fold scores; boot: [B, problems] resampled indices.
    Returns (AUROC averaged over draws, 2.5% and 97.5% bootstrap percentiles of that average).
    The CI covers resampling of problems only (folds and fitted probes are held fixed)."""
    point = float(np.mean([roc_auc_score(y, sc) for sc in S]))
    yb = y[boot]                                           # [B, n]
    r = rankdata(S[:, boot], axis=-1)                      # [D, B, n], ties -> average rank
    n1 = yb.sum(1)
    auc = ((r * yb).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * (yb.shape[1] - n1))  # Mann-Whitney, [D, B]
    lo, hi = np.percentile(auc.mean(0), [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--K", type=int, default=20, help="heads concatenated for the top-K / random-K curves")
    ap.add_argument("--n_rand", type=int, default=10, help="random head sets averaged for the rand-K curve")
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples for the 95%% CIs")
    ap.add_argument("--recompute", action="store_true", help="redo the GPU forward even if the cache exists")
    args = ap.parse_args()
    d = Path(args.out_dir)
    cache = d / CACHE

    if cache.exists() and not args.recompute:
        f = np.load(cache)
        heads, resid, y, ids, head_layer, head_kind = (f[k] for k in ["heads", "resid", "y", "ids", "head_layer", "head_kind"])
    else:
        heads, resid, y, ids, head_layer, head_kind = extract_feats(d)
        np.savez(cache, heads=heads, resid=resid, y=y, ids=ids, fracs=np.array(FRACS), head_layer=head_layer,
                 head_kind=head_kind)
        print(f"cached -> {cache}")
    lens, len_ids = length_feats(d)
    assert np.array_equal(len_ids, ids), "length features not aligned with cached features (try --recompute)"

    labels = [f"{f:.1f}" for f in FRACS] + ["answer"]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
    rng = np.random.default_rng(0)
    boot = np.random.default_rng(1).integers(0, len(y), (args.n_boot, len(y)))  # same resamples for every point
    print(f"\n{d.name}: n={len(y)}, {y.mean():.1%} wrong, K={args.K}, rand-K avg of {args.n_rand}, "
          f"95% CI from {args.n_boot} bootstraps")
    print(f"{'progress':>9s}" + "".join(f"  {c:>19s}" for c in CURVES))
    res = []
    for p, lab in enumerate(labels):
        H = heads[p].reshape(len(y), -1, HEAD_DIM).astype(np.float32)
        S = curve_point(H, resid[p].astype(np.float32), lens[p], y, folds, args.K, args.n_rand, rng)
        r = {k: auc_ci(S[k], y, boot) for k in CURVES}
        res.append(r)
        sel = np.concatenate(SELECTED[-len(folds):])  # the K heads picked in each of the 5 training folds
        picked = f"  picked: {np.mean(head_kind[sel] == 1):.0%} DeltaNet, layers " + \
                 " ".join(f"L{l}" for l in np.unique(head_layer[sel])[:12])
        print(f"{lab:>9s}" + "".join(f"  {m:.3f} [{lo:.3f},{hi:.3f}]" for m, lo, hi in r.values()) + picked, flush=True)

    OUT.mkdir(exist_ok=True)
    stem = OUT / f"head_step_{d.name}_all896_K{args.K}"

    x = np.array(FRACS + [1.0])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, style in [("heads top-K", dict(color="C0", marker="o")),
                        ("heads rand-K", dict(color="C0", marker="o", ls="--", alpha=0.5)),
                        ("resid", dict(color="C1", marker="s")),
                        ("length", dict(color="gray", marker="^", ls="-."))]:
        m, lo, hi = np.array([r[name] for r in res]).T
        lab = {"heads rand-K": f"heads rand-{args.K} (mean of {args.n_rand})", "resid": "residual (best layer)",
               "length": "length baseline (log tokens, log steps)"}.get(name, name.replace("K", str(args.K)))
        ax.plot(x[:-1], m[:-1], label=lab, **style)          # pre-answer curve
        ax.fill_between(x[:-1], lo[:-1], hi[:-1], color=style["color"], alpha=0.08 if "rand" in name else 0.15, lw=0)
        ax.errorbar(x[-1], m[-1], yerr=[[m[-1] - lo[-1]], [hi[-1] - m[-1]]], ls="none", capsize=3,
                    **{k: v_ for k, v_ in style.items() if k != "ls"})  # answer point
    ax.axvline(0.95, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f:g}" for f in FRACS] + ["+answer"], fontsize=8)
    ax.set_xlabel("fraction of GPT's steps seen by Qwen3.5-9B (final answer step excluded until '+answer')")
    ax.set_ylabel("AUROC (GPT final answer wrong), 5-fold CV")
    ax.axhline(0.5, color="gray", lw=0.5)
    ax.set_title(f"Early warning on {d.name} (896 attn+DeltaNet heads)  (n={len(y)}, {y.mean():.0%} wrong; bands = 95% bootstrap CI)",
                 fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{stem}.png", dpi=150)


if __name__ == "__main__":
    main()
