"""Build gpt/chembench.jsonl and gpt/legalbench.jsonl in the format the generation scripts read (id, question, gold, source, ...).

ChemBench (jablonkagroup/ChemBench, without the chemical_preference subset): every question keeps the authors' tags;
qtype = knowledge / reasoning / calculation / mixed from the requires-* keywords. Multiple choice (one or several correct
options, gold = sorted letters) or numeric (gold = number, graded with 1% tolerance).
LegalBench (nguha/legalbench): rule-recall tasks (category rule: the rule must be known) and rule-conclusion tasks
(category conclusion: the rule is stated in the prompt and must be applied), as grouped in the benchmark's tasks.py.
The task's own base prompt (with its few-shot examples) is used; at most CAP test items per task, seed 0.
Usage: python make_kn_data.py <dir with bp_<task>.txt>
"""
import json
import random
import re
import sys
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset

HERE = Path(__file__).resolve().parent
BP = Path(sys.argv[1])
CAP = {"international_citizenship_questions": 1500, "nys_judicial_ethics": 292, "citation_prediction_classification": 108}
RULE = list(CAP)
CONC = ["abercrombie", "diversity_1", "diversity_2", "diversity_3", "diversity_4", "diversity_5", "diversity_6", "hearsay",
        "personal_jurisdiction", "telemarketing_sales_rule", "ucc_v_common_law"]

out, n = [], 0
for cfg in get_dataset_config_names("jablonkagroup/ChemBench"):
    if cfg == "chemical_preference":
        continue
    for r in load_dataset("jablonkagroup/ChemBench", cfg)["train"]:
        ex = r["examples"][0]
        req = sorted(k[9:] for k in r["keywords"] if k.startswith("requires-"))
        rec = {"id": n, "source": "chembench", "subset": cfg, "uuid": r["uuid"], "requires": req,
               "qtype": req[0] if len(req) == 1 else "mixed"}
        if ex["target_scores"]:
            opts = list(json.loads(ex["target_scores"]).items())
            if len(opts) > 26:
                continue
            L = [chr(65 + i) for i in range(len(opts))]
            rec.update(kind="mcq", n_choices=len(opts), gold=",".join(l for l, (_, s) in zip(L, opts) if s > 0),
                       question=ex["input"].strip() + "\n\nOptions:\n" + "\n".join(f"{l}. {t}" for l, (t, _) in zip(L, opts)))
        else:
            rec.update(kind="num", gold=str(ex["target"]).strip(), question=ex["input"].strip())
        out.append(rec)
        n += 1
with open(HERE / "gpt" / "chembench.jsonl", "w") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
print("chembench", len(out), {k: sum(r["qtype"] == k for r in out) for k in ("knowledge", "reasoning", "calculation", "mixed")},
      {k: sum(r["kind"] == k for r in out) for k in ("mcq", "num")})

out, n = [], 0
for cat, tasks in (("rule", RULE), ("conclusion", CONC)):
    for t in tasks:
        bp = (BP / f"bp_{t}.txt").read_text()
        test = list(load_dataset("nguha/legalbench", t)["test"])
        labels = sorted({str(r["answer"]).strip() for r in test})
        random.Random(0).shuffle(test)
        for r in test[:CAP.get(t, 300)]:
            q = re.sub(r"\{\{(\w+)\}\}", lambda m: str(r[m.group(1)]), bp).rstrip()
            out.append({"id": n, "source": "legalbench", "task": t, "category": cat, "labels": labels,
                        "gold": str(r["answer"]).strip(), "index": str(r["index"]),
                        "question": q + f"\n\n(Solve the last item above. Allowed answers: {', '.join(labels)}.)"})
            n += 1
with open(HERE / "gpt" / "legalbench.jsonl", "w") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
print("legalbench", len(out), {c: sum(r["category"] == c for r in out) for c in ("rule", "conclusion")},
      {t: sum(r["task"] == t for r in out) for t in RULE + CONC})
