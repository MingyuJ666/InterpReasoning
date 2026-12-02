"""Print the Table 5 numbers from results/replay_<key>.json. Usage: python rq3/table.py [nsel]"""
import json, sys
from pathlib import Path
R = json.load(open(Path(__file__).resolve().parent / "results" / f"replay_{sys.argv[1] if len(sys.argv) > 1 else 'nsel'}.json"))
COLS = ["qwen3|aime", "qwen3|fresh", "qwen35|aime", "qwen35|fresh", "qwen35|lexam500", "qwen35|medxpertqa500"]
r1 = lambda v: round(100 * v + 1e-9, 1)  # noqa: E731
print(f"{'':24s}" + "".join(f"{c:>22s}" for c in COLS))
rows = [("One solution", lambda d: d["acc_one"]), ("Majority vote of five", lambda d: d["fix_vote"][4])]
rows += [(n, lambda d, k=k: d["main"].get(k)) for n, k in [("Majority vote", "fix_vote"), ("Head-probe vote", "fix_head"), ("Neuron-probe vote", "fix_probe"),
         ("Agreement only", "vote"), ("Stated confidence", "self"), ("Reader as judge", "judge"), ("Head probe (ours)", "head"), ("Neuron probe (ours)", "probe")]]
for n, f in rows:
    print(f"{n:24s}" + "".join(f"{'--' if f(R[c]) is None else format(r1(f(R[c])), '.1f'):>22s}" for c in COLS))
