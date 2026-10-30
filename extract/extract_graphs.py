"""CRV attribution-graph features for each trajectory's last step before the final answer.

Per trajectory, the prompt is the Llama-template text up to and including the last step before the answer is stated
(the same position train_probe.py reads). circuit-tracer attributes it with facebook/crv-8b-instruct-transcoders,
and CRV's advanced_graph_features (CRV/features/feature_extraction.py: pruned node / error counts, logit stats,
per-layer feature counts, edge and topology stats) are computed on the pruned graph.

Graphs are not saved (the dense adjacency is GBs at these lengths). One JSON line per trajectory is appended to
<out_dir>/graph_feats.jsonl, so runs resume and can be sharded with --start/--n. Prompts longer than --max_tokens
are skipped (recorded with "skipped").

Needs the TopK fork of circuit-tracer: pip install git+https://github.com/zsquaredz/circuit-tracer

Usage (from gpt51_crv/):
  CUDA_VISIBLE_DEVICES=2 python -m extract.extract_graphs --out_dir out/aime_gpt-5.1_none --n 50
  CUDA_VISIBLE_DEVICES=2 python -m extract.extract_graphs --out_dir out/aime_gpt-5.1_none --max_tokens 2048
"""
import argparse
import json
import sys
import time
from pathlib import Path

from extract.gen_traj import ROOT, answer_step, load_crv

N_LAYERS = 32
FEATURE_NAMES = (
    ["n_active", "n_pruned_feat", "n_pruned_err", "top_logit_prob", "logit_entropy", "mean_node_influence",
     "err_influence_sum", "err_influence_mean", "act_mean", "act_max", "act_std"]
    + [f"layer{l}_count" for l in range(N_LAYERS)]
    + ["sum_edge_weights", "mean_edge_weights", "std_edge_weights", "n_edges_pruned", "graph_density",
       "n_connected_components", "mean_degree_centrality", "max_degree_centrality", "mean_betweenness_centrality",
       "max_betweenness_centrality", "avg_shortest_path_length", "input_to_logit_shortest_path"]
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=2048)
    # attribution settings as in CRV/attribution/circuit_tracing.py
    ap.add_argument("--max_n_logits", type=int, default=10)
    ap.add_argument("--desired_logit_prob", type=float, default=0.95)
    ap.add_argument("--max_feature_nodes", type=int, default=8192)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--offload", default="cpu", choices=["cpu", "disk", "none"])
    ap.add_argument("--node_threshold", type=float, default=0.8)
    args = ap.parse_args()

    # heavy imports here so train_probe_graph.py can import FEATURE_NAMES without circuit-tracer
    import torch
    from circuit_tracer import ReplacementModel, attribute
    sys.path.insert(0, str(ROOT / "CRV" / "features"))
    from feature_extraction import GraphDataset

    out_dir = Path(args.out_dir)
    out_path = out_dir / "graph_feats.jsonl"
    done = {json.loads(l)["id"] for l in open(out_path)} if out_path.exists() else set()
    data = load_crv(out_dir)[args.start:None if args.n is None else args.start + args.n]
    todo = [e for e in data if e["expression_id"] not in done]
    print(f"{len(todo)} to attribute ({len(done)} already in {out_path})")

    model = ReplacementModel.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", "facebook/crv-8b-instruct-transcoders",
                                             dtype=torch.bfloat16)
    featurize = GraphDataset([])._extract_advanced_features

    with open(out_path, "a") as f:
        for e in todo:
            k = answer_step(e)
            if k == 0:
                continue
            step = e["step_expressions"][k - 1]
            prompt = step["formatted_assistant_content_after"]
            n_tok = len(model.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            rec = {"id": e["expression_id"], "step_number": step["step_number"], "n_tokens": n_tok}
            if n_tok > args.max_tokens:
                rec["skipped"] = f"> max_tokens {args.max_tokens}"
            else:
                t = time.time()
                try:
                    graph = attribute(prompt=prompt, model=model, max_n_logits=args.max_n_logits,
                                      desired_logit_prob=args.desired_logit_prob, batch_size=args.batch_size,
                                      max_feature_nodes=args.max_feature_nodes,
                                      offload=None if args.offload == "none" else args.offload, verbose=False)
                    rec["feats"] = [float(x) for x in featurize(graph, node_threshold=args.node_threshold)]
                    assert len(rec["feats"]) == len(FEATURE_NAMES)
                    del graph
                except torch.OutOfMemoryError:
                    rec["skipped"] = "oom"
                rec["seconds"] = round(time.time() - t, 1)
                torch.cuda.empty_cache()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            status = rec.get("skipped") or f"{rec['seconds']}s"
            print(f"id {rec['id']}: {n_tok} tokens, {status}", flush=True)


if __name__ == "__main__":
    main()
