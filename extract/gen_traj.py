"""Generate GPT-5.1 step-by-step math trajectories.

Only <out_dir>/raw.jsonl is written: one line per problem {id, question, gold, pred, correct, response}.
CRV-format steps are rebuilt in memory with load_crv(out_dir).

Usage (from repository root):
  python -m extract.gen_traj --n 20                     # first 20 AIME problems
  python -m extract.gen_traj --dataset aime --start 700 --n 100 --reasoning_effort none
  python -m extract.gen_traj --n 200 --reasoning_effort high --workers 8
  python -m extract.gen_traj --dataset omnimath --n 1000 --reasoning_effort none   # random 1000 of Omni-MATH (gradable subset)
  python -m extract.gen_traj --dataset theoremqa --n 1000 --reasoning_effort none  # all text-only numeric TheoremQA (OOD)
"""
import argparse
import ast
import itertools
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from math_verify import parse, verify
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[2]  # optional parent workspace holding .env
from extract.process_cot_steps import parse_cot_steps  # copied from facebookresearch/CRV

# Hard competition sets; answers are graded with math-verify
# name: (repo, question col, answer col[, split])
HF_DATASETS = {
    "lexam": ("LEXam-Benchmark/LEXam", "question", "gold", "test"),
    "aime": ("di-zhang-fdu/AIME_1983_2024", "Question", "Answer"),    # 933 problems
    "aime2025": ("MathArena/aime_2025", "problem", "answer"),          # 30
    "hmmt2025": ("MathArena/hmmt_feb_2025", "problem", "answer"),      # 30
    "aime2026": ("MathArena/aime_2026", "problem", "answer"),          # 30
    "hmmt_feb2026": ("MathArena/hmmt_feb_2026", "problem", "answer"),  # 33
    "hmmt_nov2025": ("MathArena/hmmt_nov_2025", "problem", "answer"),  # 30
    "smt2025": ("MathArena/smt_2025", "problem", "answer"),            # 53
    "cmimc2025": ("MathArena/cmimc_2025", "problem", "answer"),        # 40
    "brumo2025": ("MathArena/brumo_2025", "problem", "answer"),        # 30
    "beyondaime": ("ByteDance-Seed/BeyondAIME", "problem", "answer", "test"),  # 100
    "omnimath": ("KbsdJames/Omni-MATH", "problem", "answer", "test"),  # 4428, olympiad-level, mostly non-integer answers
    "medxpertqa": ("TsinghuaC3I/MedXpertQA", "question", "label", "test"),
    "theoremqa": ("TIGER-Lab/TheoremQA", "Question", "Answer", "test"),  # 800, STEM theorem application (OOD)
}
# Sets stored grouped by source: shuffled once (seed 0) so --start/--n slices are random samples,
# filtered to problems we can grade reliably, and keeping these extra columns in raw.jsonl.
SHUFFLED = {"omnimath", "theoremqa"}
KEEP_ROW = {
    "omnimath": lambda d: gradable_gold(str(d["answer"])),
    # text-only, numeric answers (drops bool = coin-flip labels, lists/options = unreliable grading, images)
    "theoremqa": lambda d: d["Picture"] is None and d["Answer_type"] in ("integer", "float"),
}
META = {"medxpertqa": ("medical_task", "body_system", "question_type"), "omnimath": ("difficulty", "domain"), "theoremqa": ("Answer_type",)}
# Relative tolerance for numeric answers (gold floats are rounded, GPT's may be more or less precise)
REL_TOL = {"theoremqa": 0.01}


def gradable_gold(a):
    """Gold is one math object math-verify can grade: no prose / \\text, no multi-line or long answers
    (where a partial answer could be parsed as a match), and \\boxed{gold} verifies against itself."""
    a = a.strip()
    if not a or "\n" in a or "$" in a or len(a) > 60 or re.search(r"[a-zA-Z]{3,}", re.sub(r"\\[a-zA-Z]+", " ", a)):
        return False
    return verify(parse(f"${a}$"), parse(f"\\boxed{{{a}}}"))
# Competitions from 2025 on, pooled into one held-out set (ids run over the concatenation, in this order).
# Only integer-answer problems are kept, so grading is unambiguous (ids keep their place in the concatenation).
COMPOSITES = {
    "fresh": ["aime2025", "hmmt2025", "aime2026", "hmmt_feb2026", "hmmt_nov2025", "smt2025", "cmimc2025",
              "brumo2025", "beyondaime"],
}

# System prompt used by CRV for Llama (kept verbatim in the Llama template below)
CRV_SYSTEM = "Solve the following math problem step by step."
# What we actually send to GPT, so its output matches the Llama "## Step N:" format CRV parses
GPT_SYSTEM = (
    "Solve the following math problem step by step.\n"
    "Format requirements:\n"
    "- Write each step as '## Step N: <short title>' on its own line, followed by the work for that step.\n"
    "- Keep each step to a single small calculation or deduction.\n"
    "- Finish with a final line exactly of the form: The final answer is: $\\boxed{<number>}$"
)


MEDICAL_SYSTEM = "Solve the following medical multiple-choice question step by step."
GPT_MEDICAL_SYSTEM = (
    MEDICAL_SYSTEM + "\n"
    "Write each step as '## Step N: <short title>' on its own line, followed by the explanation.\n"
    "Keep each step to a single small deduction. Select exactly one option A through J.\n"
    "Finish with a final line exactly of the form: The final answer is: $\\boxed{<letter>}$"
)


# Answer parsers per task. Only the response's last line is read (never a choice mentioned mid-reasoning).
# GPT varies the wrapper around the box ("Die final answer is:", "**...**", "\(...\)") and sometimes writes
# \boxed{\text{C}}, so we take the last \boxed{...} on that line and validate its content per task.
BOXED = re.compile(r"\\boxed\{\s*(?:\\(?:text|mathrm|textbf)\{)?\s*\(?([^{}()]*?)\)?\s*\}?\s*\}")


def _last_line(response):
    lines = response.strip().splitlines()
    return lines[-1].strip() if lines else ""


def parse_medical_answer(response):
    """MedXpertQA: one choice letter A-J."""
    last = _last_line(response)
    boxed = BOXED.findall(last)
    cand = boxed[-1] if boxed else None
    if cand is None:  # unboxed: "Final answer: C" / "C"
        m = re.fullmatch(r"\W*(?:(?:the\s+)?final answer(?: is)?\s*:?\s*)?\(?([A-J])\)?\W*", last, re.I)
        cand = m and m.group(1)
    return cand.upper() if cand and re.fullmatch(r"[A-Ja-j]", cand) else None


LEGAL_SYSTEM = "Solve the following legal multiple-choice question step by step."
GPT_LEGAL_SYSTEM = (
    LEGAL_SYSTEM + "\n"
    "Use the question's language. Apply its stated jurisdiction and legal context.\n"
    "Write each step as '## Step N: <short title>' followed by a small deduction.\n"
    "Select exactly one numbered answer choice. Option numbers are zero-based.\n"
    "Finish with: The final answer is: $\\boxed{<option number>}$"
)


def parse_legal_answer(response, n_choices):
    """LEXam MCQ: one option index 0..n_choices-1."""
    last = _last_line(response)
    boxed = BOXED.findall(last)
    cand = boxed[-1] if boxed else None
    if cand is None:  # unboxed: "Final answer: 2" / "2"
        m = re.fullmatch(r"\W*(?:(?:the\s+)?final answer(?: is)?\s*:?\s*)?(\d+)\W*", last, re.I)
        cand = m and m.group(1)
    if cand and re.fullmatch(r"\d+", cand) and int(cand) < n_choices:
        return str(int(cand))
    return None


def load_lexam():
    from datasets import load_dataset
    out = []
    for n in (4, 8, 16, 32):
        subset = f"mcq_{n}_choices"
        for row in load_dataset("LEXam-Benchmark/LEXam", subset, split="test"):
            choices = ast.literal_eval(row["choices"])
            if not isinstance(choices, list) or len(choices) != n or not 0 <= row["gold"] < n:
                raise ValueError(f"Invalid LEXam row: {subset}/{row['id']}")
            question = row["question"] + "\n\nAnswer choices (zero-based option numbers):\n" + "\n".join(
                f"({i}) {choice}" for i, choice in enumerate(choices))
            out.append({"expression_id": len(out), "original_expression": question,
                        "correct_value": str(row["gold"]), "source": "lexam",
                        "dataset_id": row["id"], "subset": subset, "n_choices": n,
                        **{k: row[k] for k in ("course", "language", "area", "jurisdiction", "year",
                                               "n_statements", "none_as_an_option", "negative_question")}})
    return out


LLAMA_PREFIX = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)


def load_env():
    env_path = (REPO_ROOT / ".env") if (REPO_ROOT / ".env").exists() else (ROOT / ".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    keys = [k for k in os.environ.get("OPENAI_API_KEYS", os.environ.get("OPENAI_API_KEY", "")).split(",") if k]
    if not keys:
        sys.exit("No API key: set OPENAI_API_KEYS in ../.env")
    return os.environ.get("OPENAI_BASE_URL"), keys


def grade(rec):
    """Fill pred/correct with math-verify (uses signal timeouts, so call from the main thread)."""
    if rec.get("source") == "lexam":
        rec["pred"] = parse_legal_answer(rec["response"], rec["n_choices"])
        rec["correct"] = rec["pred"] == rec["gold"]
        return rec
    if rec.get("source") == "medxpertqa":
        rec["pred"] = parse_medical_answer(rec["response"])
        rec["correct"] = rec["pred"] == rec["gold"]
        return rec
    p = parse(rec["response"])
    rec["pred"] = p[-1] if p else None
    rec["correct"] = verify(parse(f"${rec['gold']}$"), p)
    tol = REL_TOL.get(rec.get("source"))
    if tol and not rec["correct"] and p:
        try:
            g, v = float(rec["gold"]), float(p[0].evalf())
            rec["correct"] = abs(v - g) <= tol * max(abs(g), 1e-9)
        except (TypeError, ValueError, AttributeError):
            pass
    return rec


def load_problems(name):
    """Return [{expression_id, original_expression, correct_value}] in CRV field names."""
    if name == "lexam":
        return load_lexam()
    from datasets import load_dataset
    out = []
    for src in COMPOSITES.get(name, [name]):
        repo, q_col, a_col, split = (*HF_DATASETS[src], "train")[:4]
        if src == "medxpertqa":
            from huggingface_hub import hf_hub_download
            med_file = hf_hub_download(
                repo_id="TsinghuaC3I/MedXpertQA",
                filename="Text/test.jsonl",
                repo_type="dataset",
            )
            rows = list(load_dataset("json", data_files={"test": med_file}, split="test"))
        else:
            rows = list(load_dataset(repo, split=split))
        if src in SHUFFLED:
            random.Random(0).shuffle(rows)
            rows = [d for d in rows if KEEP_ROW[src](d)]
        for d in rows:
            if src == "medxpertqa":
                if set(d["options"]) != set("ABCDEFGHIJ") or d[a_col] not in "ABCDEFGHIJ":
                    raise ValueError(f"Invalid MedXpertQA options/label: {d['id']}")
                if "Answer Choices:" not in d[q_col]:
                    d = dict(d)
                    d[q_col] += "\nAnswer Choices:\n" + "\n".join(
                        f"({letter}) {d['options'][letter]}" for letter in "ABCDEFGHIJ")
            out.append({"expression_id": len(out), "original_expression": d[q_col],
                        "correct_value": str(d[a_col]), "source": src,
                        **{k: d[k] for k in META.get(src, ())},
                        **({"dataset_id": d["id"]} if src == "medxpertqa" else {})})
    if name in COMPOSITES:
        out = [p for p in out if re.fullmatch(r"-?\d+", p["correct_value"].strip())]
    return out


def to_crv_entry(rec):
    steps = parse_cot_steps(rec["response"])
    prefix = LLAMA_PREFIX.format(
        system=LEGAL_SYSTEM if rec.get("source") == "lexam" else (MEDICAL_SYSTEM if rec.get("source") == "medxpertqa" else CRV_SYSTEM),
        question=rec["question"])
    out, prev = [], ""
    for i, st in enumerate(steps):
        after = st["content"] if not prev else prev + "\n\n" + st["content"]
        out.append({
            "step_number": i,
            "step_content": st["content"],
            "assistant_content_before": prev,
            "assistant_content_after": after,
            "step_label": None,
            "formatted_assistant_content_before": prefix + prev,
            "formatted_assistant_content_after": prefix + after,
        })
        prev = after
    return {
        "expression_id": rec["id"],
        "original_expression": rec["question"],
        "correct_value": rec["gold"],
        "predicted_value": rec["pred"],
        "total_steps": len(out),
        "step_expressions": out,
    }


def load_crv(out_dir):
    """CRV-style entries (schema of CRV's gsm8k.annotated.json) built from <out_dir>/raw.jsonl."""
    recs = sorted((json.loads(l) for l in open(Path(out_dir) / "raw.jsonl")), key=lambda r: r["id"])
    return [to_crv_entry(r) for r in recs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aime", choices=list(HF_DATASETS) + list(COMPOSITES))
    ap.add_argument("--model", default="gpt-5.1")
    ap.add_argument("--reasoning_effort", default="medium", choices=["none", "low", "medium", "high"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out_dir", default=None, help="default: out/<dataset>_<model>_<effort>")
    args = ap.parse_args()

    out_dir = Path(args.out_dir or Path(__file__).resolve().parents[1] / "out"
                   / f"{args.dataset}_{args.model}_{args.reasoning_effort}")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"

    base_url, keys = load_env()
    clients = itertools.cycle([OpenAI(api_key=k, base_url=base_url, timeout=600) for k in keys])
    lock = threading.Lock()

    data = load_problems(args.dataset)[args.start:args.start + args.n]
    done = set()
    if raw_path.exists():
        done = {json.loads(l)["id"] for l in open(raw_path)}
    todo = [d for d in data if d["expression_id"] not in done]
    print(f"{len(todo)} to generate ({len(done)} already in {raw_path})")

    def run(item):
        with lock:
            client = next(clients)
        for attempt in range(5):
            try:
                kw = {} if args.reasoning_effort == "none" else {"reasoning_effort": args.reasoning_effort}
                r = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "system", "content": GPT_LEGAL_SYSTEM if item["source"] == "lexam" else (GPT_MEDICAL_SYSTEM if item["source"] == "medxpertqa" else GPT_SYSTEM)},
                              {"role": "user", "content": item["original_expression"]}],
                    **kw,
                )
                text = r.choices[0].message.content or ""
                return {
                    "id": item["expression_id"],
                    "question": item["original_expression"],
                    "gold": item["correct_value"],
                    "source": item["source"],
                    **{k: item[k] for k in ("difficulty", "domain", "Answer_type", "dataset_id", "medical_task", "body_system", "question_type", "subset", "n_choices", "course", "language", "area", "jurisdiction", "year", "n_statements", "none_as_an_option", "negative_question") if k in item},
                    "response": text,
                }
            except Exception as e:
                print(f"[id {item['expression_id']}] attempt {attempt}: {e}")
                time.sleep(2 ** attempt)
        return None

    with ThreadPoolExecutor(args.workers) as ex, open(raw_path, "a") as f:
        for fut in as_completed([ex.submit(run, d) for d in todo]):
            rec = fut.result()
            if rec:
                rec = grade(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"id {rec['id']}: pred={rec['pred']} gold={rec['gold']} correct={rec['correct']}")

    crv = load_crv(out_dir)
    acc = sum(json.loads(l)["correct"] for l in open(raw_path)) / max(len(crv), 1)
    print(f"{len(crv)} trajectories, acc={acc:.3f}, avg steps={sum(c['total_steps'] for c in crv)/max(len(crv),1):.1f}")
    print(f"saved {raw_path}")


if __name__ == "__main__":
    main()
