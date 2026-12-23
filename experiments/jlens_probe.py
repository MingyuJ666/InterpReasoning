"""Jacobian lens (J-lens, Anthropic 2026, github.com/anthropics/jacobian-lens) on the early-warning probe: is Llama's
"GPT will end wrong" signal something it could *verbalize* (in the J-space) or latent?

  lens_l(h) = unembed(J_l @ h),  J_l = E[d h_final / d h_l]  averaged over generic web text.
  J-lens vector of token t at layer l = row t of W_U diag(g) J_l (a direction in layer-l residual space; g = final
  RMSNorm gain folded into W_U). An activation's "J-space content" = its top-k lens tokens; its J-space component =
  projection onto the span of those k J-lens vectors (the paper's "suppress the top-k J-space contents" ablation
  removes exactly this component).

Subcommands
  fit      (GPU)  fit J_l for Llama-3.1-8B-Instruct on WikiText (as in the jlens README); shardable, then `merge`.
  merge           combine shard lenses into one file.
  analyze  (CPU)  reads <out_dir>/head_step_feats.npz (from probe_head_step.py) + the lens; three analyses:
    1 decode : diff-of-means direction mean(h|wrong) - mean(h|right) decoded by J-lens and logit lens
               -> top tokens pushed toward "wrong" / toward "right", per layer   (outputs/jlens_<ds>_decode.txt)
    2 errword: zero-parameter detector = lens log-prob mass on error words (" wrong", " mistake", ...);
               AUROC per layer x progress, J-lens vs logit lens, no training            (outputs/jlens_<ds>_errword.png)
    3 split  : 5-fold CV probe AUROC on h, on its J-space component (top-k lens tokens), and on the remainder
                                                                                         (outputs/jlens_<ds>_split.png)
  Cached resid layer l = output of block l (= hidden_states[l+1]); layer 31 in the cache is post-final-norm, and the
  lens only has source layers 0..30, so analyses use layers <= 30.

Setup (once):  pip install git+https://github.com/anthropics/jacobian-lens   (needs transformers>=5.5)
Usage (from gpt51_crv/):
  CUDA_VISIBLE_DEVICES=1 python -m experiments.jlens_probe fit --n_prompts 100
  # or sharded over GPUs:  ... fit --n_prompts 100 --shard 0 --n_shards 2 ; ... --shard 1 --n_shards 2 ; then  merge
  python -m experiments.jlens_probe merge
  python -m experiments.jlens_probe analyze out/fresh_gpt-5.1_none
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.probe_head_step import FRACS, MODEL, OUT
from train_probe import clf

LENS_DIR = Path(__file__).resolve().parents[1] / "out" / "jlens"
LENS = LENS_DIR / "Llama-3.1-8B-Instruct.pt"
ERROR_WORDS = [" wrong", " incorrect", " mistake", " error", " Wait", " wait", " actually", " oops", " flawed",
               " invalid"]
LABELS = [f"{f:.1f}" for f in FRACS] + ["answer"]


# ---------------------------------------------------------------- fit / merge (GPU)

def cmd_fit(args):
    import torch
    import transformers
    import jlens
    from jlens.examples import load_wikitext_prompts

    jlens.configure_logging()
    LENS_DIR.mkdir(parents=True, exist_ok=True)
    prompts = load_wikitext_prompts(args.n_prompts)[args.shard::args.n_shards]
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = jlens.from_hf(hf, tok)
    tag = f"_shard{args.shard}of{args.n_shards}" if args.n_shards > 1 else ""
    lens = jlens.fit(model, prompts, dim_batch=args.dim_batch, max_seq_len=128,
                     checkpoint_path=str(LENS_DIR / f"ckpt{tag}.pt"), checkpoint_every=10)
    path = LENS if not tag else LENS_DIR / f"lens{tag}.pt"
    lens.save(str(path))
    print(f"saved {lens} -> {path}")


def cmd_merge(args):
    import jlens

    shards = sorted(LENS_DIR.glob("lens_shard*of*.pt"))
    lens = jlens.JacobianLens.merge([jlens.JacobianLens.load(str(p)) for p in shards])
    lens.save(str(LENS))
    print(f"merged {len(shards)} shards -> {lens} -> {LENS}")


# ---------------------------------------------------------------- analyze (CPU)

def load_unembed():
    """W_U [vocab, d] with the final RMSNorm gain folded in, the norm eps, and the tokenizer (float32, CPU)."""
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    g = hf.model.norm.weight.float()
    W = hf.lm_head.weight.float() * g  # row t = g * u_t, so W @ x = W_U (g * x)
    eps = hf.config.rms_norm_eps
    del hf
    return W, eps, tok


def lens_logprobs(h, J, W, eps, chunk=256):
    """log-softmax of unembed(J h) for h [N, d] (J = None -> logit lens). Returns [N, vocab] float32 torch."""
    import torch

    out = []
    for i in range(0, len(h), chunk):
        z = h[i:i + chunk] if J is None else h[i:i + chunk] @ J.T
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
        out.append(torch.log_softmax(z @ W.T, -1))
    return torch.cat(out)


def cv_auc(X, y, folds):
    s = np.zeros(len(y))
    for tr, te in folds:
        s[te] = clf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)


def cmd_analyze(args):
    import torch

    torch.set_grad_enabled(False)
    d = Path(args.out_dir)
    f = np.load(d / "head_step_feats.npz")
    resid, y = f["resid"], f["y"]  # [P, N, 32, 4096]
    lens_ckpt = torch.load(args.lens, map_location="cpu", weights_only=True)
    layers = [l for l in args.layers if l in lens_ckpt["J"]]
    J = {l: lens_ckpt["J"][l].float() for l in layers}
    W, eps, tok = load_unembed()
    enc = {w: tok.encode(w, add_special_tokens=False) for w in ERROR_WORDS}
    err_ids = sorted({ids[0] for ids in enc.values() if len(ids) == 1})  # single-token words only
    print(f"{d.name}: n={len(y)}, {y.mean():.1%} wrong; layers {layers}; "
          f"error tokens {[tok.decode([i]) for i in err_ids]} (multi-token, dropped: "
          f"{[w for w, ids in enc.items() if len(ids) > 1]})")
    OUT.mkdir(exist_ok=True)
    stem = OUT / f"jlens_{d.name}"
    H = lambda p, l: torch.from_numpy(resid[p, :, l].astype(np.float32))

    # 1 decode the diff-of-means direction
    lines = []
    for p in [LABELS.index(x) for x in args.decode_points]:
        for l in layers:
            h = H(p, l)
            v = h[y == 1].mean(0) - h[y == 0].mean(0)
            for name, Jl in [("J-lens", J[l]), ("logit-lens", None)]:
                z = W @ (v if Jl is None else Jl @ v)  # linear readout of a direction (RMS scale drops out of ranks)
                up, down = z.topk(args.n_show).indices, (-z).topk(args.n_show).indices
                lines.append(f"[{LABELS[p]:>6s} L{l:2d} {name:10s}] ->wrong: "
                             + " ".join(repr(tok.decode([i])) for i in up)
                             + "\n" + " " * 30 + "->right: " + " ".join(repr(tok.decode([i])) for i in down))
    Path(f"{stem}_decode.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 * len(layers)]), f"\n... full list in {stem}_decode.txt\n")

    # 2 zero-parameter error-word detector, and 3 J-space split
    P = len(LABELS)
    err = {k: np.full((len(layers), P), np.nan) for k in ["J-lens", "logit-lens"]}
    split = {k: np.full((len(layers), P), np.nan) for k in ["full h", "J-space part", "remainder"]}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
    for li, l in enumerate(layers):
        for p in range(P):
            h = H(p, l)
            for name, Jl in [("J-lens", J[l]), ("logit-lens", None)]:
                lp = lens_logprobs(h, Jl, W, eps)
                err[name][li, p] = roc_auc_score(y, torch.logsumexp(lp[:, err_ids], -1).numpy())
                if name == "J-lens":
                    top = lp.topk(args.k, -1).indices  # [N, k] current J-space contents (label-free)
            V = W[top] @ J[l]  # [N, k, d] J-lens vectors of each sample's top-k tokens
            coef = torch.linalg.lstsq(V.transpose(1, 2), h.unsqueeze(-1)).solution  # [N, k, 1]
            hJ = (V.transpose(1, 2) @ coef).squeeze(-1)  # projection of h onto span(V)
            for name, X in [("full h", h), ("J-space part", hJ), ("remainder", h - hJ)]:
                split[name][li, p] = cv_auc(X.numpy(), y, folds)
            print(f"L{l:2d} {LABELS[p]:>6s}  errword J {err['J-lens'][li, p]:.3f} logit {err['logit-lens'][li, p]:.3f}"
                  f" | probe full {split['full h'][li, p]:.3f} J-part {split['J-space part'][li, p]:.3f}"
                  f" rest {split['remainder'][li, p]:.3f}  (|hJ|/|h| {(hJ.norm(dim=1) / h.norm(dim=1)).mean():.2f})",
                  flush=True)

    x = FRACS + [1.0]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axs, err):
        im = ax.imshow(err[name], aspect="auto", cmap="RdBu_r", vmin=0.3, vmax=0.7, origin="lower")
        ax.set_title(f"{name}: error-word mass, AUROC (no training)", fontsize=9)
        ax.set_xticks(range(P), [f"{v:g}" for v in FRACS] + ["+ans"], fontsize=7)
        ax.set_xlabel("fraction of GPT's steps seen")
    axs[0].set_yticks(range(len(layers)), layers, fontsize=7)
    axs[0].set_ylabel("layer")
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.suptitle(f"{d.name}: does the lens 'say' error words more when GPT ends wrong?", fontsize=10)
    fig.savefig(f"{stem}_errword.png", dpi=150, bbox_inches="tight")

    fig, axs = plt.subplots(1, len(layers), figsize=(2.6 * len(layers), 3), sharey=True, squeeze=False)
    for li, (ax, l) in enumerate(zip(axs[0], layers)):
        for name, c in zip(split, ["k", "C2", "C3"]):
            ax.plot(x, split[name][li], marker="o", ms=3, color=c, label=name)
        ax.axhline(0.5, color="gray", lw=0.5)
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "+ans"], fontsize=7)
    axs[0, 0].set_ylabel("5-fold CV AUROC (GPT wrong)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"{d.name}: probe on J-space component (top-{args.k} lens tokens) vs remainder", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{stem}_split.png", dpi=150)
    print(f"\nsaved {stem}_decode.txt, {stem}_errword.png, {stem}_split.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fit")
    a.add_argument("--n_prompts", type=int, default=100, help="WikiText prompts (README: ~100 usable, paper 1000)")
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--n_shards", type=int, default=1)
    a.add_argument("--dim_batch", type=int, default=8, help="Jacobian rows per backward (more = more GPU memory)")
    sub.add_parser("merge")
    a = sub.add_parser("analyze")
    a.add_argument("out_dir")
    a.add_argument("--lens", default=str(LENS))
    a.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 28, 30])
    a.add_argument("--k", type=int, default=16, help="top-k lens tokens spanning an activation's J-space part")
    a.add_argument("--decode_points", nargs="+", default=["0.9", "answer"], choices=LABELS)
    a.add_argument("--n_show", type=int, default=15)
    args = ap.parse_args()
    {"fit": cmd_fit, "merge": cmd_merge, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
