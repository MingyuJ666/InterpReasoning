"""Label each step of load_crv(out_dir) as CORRECT/INCORRECT with an LLM judge,
using CRV's own GSM8K judge prompt (extract/gsm8k_judge_prompt.py).

Writes step_label (True/False) + judge_output into <out_dir>/crv_steps.labeled.json.

Usage (from gpt51_crv/):
  python -m extract.judge_steps --out_dir out/aime2025_gpt-5.1_none
  python -m extract.judge_steps --out_dir out/aime2025_gpt-5.1_none --judge_model gpt-5.5 --judge_effort high
"""
import argparse
import ast
import itertools
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from extract.gen_traj import ROOT, load_crv, load_env

PROMPT_FILE = Path(__file__).parent / "gsm8k_judge_prompt.py"  # copied from facebookresearch/CRV


def load_judge_prompt():
    src = PROMPT_FILE.read_text()
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign):
            name = node.targets[0].id
            seg = ast.get_source_segment(src, node.value)
            # user_message is an f-string with undefined names; turn it into a .format() template
            out[name] = ast.literal_eval(seg[1:] if seg.startswith("f") else seg)
    return out["system_message"], out["user_message"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_model", default="gpt-5.1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--judge_effort", default="medium", choices=["none", "low", "medium", "high"])
    ap.add_argument("--out_dir", required=True, help="a gen_traj.py output dir, e.g. out/aime2025_gpt-5.1_none")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    path = out_dir / "crv_steps.labeled.json"
    # resume: reuse labels already in crv_steps.labeled.json
    data = json.load(open(path)) if path.exists() else load_crv(out_dir)
    sys_msg, user_tmpl = load_judge_prompt()
    base_url, keys = load_env()
    clients = itertools.cycle([OpenAI(api_key=k, base_url=base_url, timeout=600) for k in keys])
    lock = threading.Lock()

    def judge(entry, step):
        prompt = user_tmpl.format(
            original_question=entry["original_expression"],
            correct_value=entry["correct_value"],
            context=step["assistant_content_before"] or "(none)",
            step=step["step_content"],
        )
        with lock:
            client = next(clients)
        for attempt in range(12):
            try:
                r = client.chat.completions.create(
                    model=args.judge_model,
                    messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                    **({} if args.judge_effort == "none" else {"reasoning_effort": args.judge_effort}),
                )
                text = (r.choices[0].message.content or "").strip()
                step["judge_output"] = text
                step["step_label"] = not text.upper().startswith("INCORRECT")
                return
            except Exception as e:
                print(f"[expr {entry['expression_id']} step {step['step_number']}] attempt {attempt}: {e}")
                time.sleep(min(60, 2 ** attempt) + random.random() * 5)

    def save():
        with lock:
            tmp = path.with_suffix(".tmp")
            json.dump(data, open(tmp, "w"), indent=1, ensure_ascii=False)
            tmp.replace(path)

    for e in data:
        e["judge_model"] = args.judge_model
    jobs = [(e, s) for e in data for s in e["step_expressions"]]
    todo = [(e, s) for e, s in jobs if s.get("step_label") is None]
    print(f"{len(todo)}/{len(jobs)} steps to judge")
    with ThreadPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(lambda js: judge(*js), todo), 1):
            if i % 50 == 0:
                save()
                print(f"{i}/{len(todo)} judged", flush=True)
    save()
    labels = [s.get("step_label") for _, s in jobs]
    print(f"{len(labels)} steps: {labels.count(True)} correct, {labels.count(False)} incorrect, "
          f"{labels.count(None)} failed -> {path}")


if __name__ == "__main__":
    main()
