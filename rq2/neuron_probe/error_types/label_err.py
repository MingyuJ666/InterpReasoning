"""Label each wrong solution: is the first decisive mistake a knowledge error or a reasoning error?

  knowledge : a fact, definition, theorem, formula, legal rule or medical fact is recalled wrongly or is missing
  reasoning : the facts used are right, but a derivation, calculation, case analysis, logical step or the application of a
              rule to the given situation goes wrong
  other     : the question is misread, the solution is cut off, or the type cannot be told
Judge: an OpenAI-compatible model (default deepseek-v4-pro, thinking off), given the question, the reference answer and the
solution. Output: out/errtype/<dataset>.jsonl with id, type, reason. Resumable. The key is read from .env and never printed.
Usage: python label_err.py --raw <raw.jsonl> --name aime [--n 20] [--workers 16]
"""
import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--model", default="deepseek-v4-pro")
ap.add_argument("--key_env", default="DEEPSEEK_API_KEY")
ap.add_argument("--base_url", default="https://api.deepseek.com")
args = ap.parse_args()
for line in open(HERE / ".env"):
    if "=" in line:
        k, v = line.strip().split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())
client = OpenAI(api_key=os.environ[args.key_env], base_url=args.base_url, timeout=300, max_retries=0)

SYS = """You review a wrong solution to an exam question. Find the first mistake that leads to the wrong final answer and classify it with this test:

knowledge: the solver believes something false about the subject matter, or lacks a needed piece of it. This covers a wrong or missing fact, definition, theorem, formula, legal rule, statute content, drug property, diagnostic criterion or guideline, and also judging a statement true or false wrongly because of what the solver believes the law, the medicine or the mathematics says. Test: a correct textbook or statute lookup of one item would have prevented the mistake.
reasoning: every fact and rule the solver relies on is correct and sufficient, but the solver goes wrong in working with them: a derivation, calculation, counting or case analysis, an unjustified assumption or leap, a logical slip, or contradicting its own earlier analysis. Test: no lookup would help; the solver had what it needed.
other: the question is misread, the solution is incomplete or cut off, or you cannot tell.

Do not default to reasoning. Decide by the test.
Reply with one JSON object and nothing else: {"reason": "<one or two sentences naming the mistake>", "type": "knowledge" | "reasoning" | "other"}"""

rows = [r for r in map(json.loads, open(args.raw)) if not r["correct"] and r["response"].strip()]
random.Random(0).shuffle(rows)
if args.n:
    rows = rows[:args.n]
out = HERE / "out" / "errtype"
out.mkdir(parents=True, exist_ok=True)
path = out / f"{args.name}.jsonl"
done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
todo = [r for r in rows if r["id"] not in done]
print(f"{args.name}: {len(rows)} wrong solutions, {len(todo)} to label", flush=True)


def call(r):
    user = f"Question:\n{r['question'][:6000]}\n\nReference answer: {r['gold']}\n\nSolution (final answer given: {r.get('pred')}):\n{r['response'][:14000]}"
    delay = 1.0
    for _ in range(6):
        try:
            c = client.chat.completions.create(model=args.model, max_tokens=300, temperature=0,
                                               messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}],
                                               extra_body={"thinking": {"type": "disabled"}})
            t = c.choices[0].message.content or ""
            m = re.search(r"\{.*\}", t, re.S)
            j = json.loads(m.group(0)) if m else {}
            if j.get("type") in ("knowledge", "reasoning", "other"):
                return {"id": r["id"], "type": j["type"], "reason": str(j.get("reason", ""))[:400],
                        "usage": [c.usage.prompt_tokens, c.usage.completion_tokens]}
        except Exception as e:
            if getattr(e, "status_code", None) in (400, 401, 402, 403):
                return {"id": r["id"], "type": None, "reason": f"error {getattr(e, 'status_code', '')}"}
        time.sleep(delay + random.random())
        delay = min(delay * 2, 16)
    return None


n_ok = 0
with open(path, "a") as f, ThreadPoolExecutor(args.workers) as ex:
    for fut in as_completed([ex.submit(call, r) for r in todo]):
        rec = fut.result()
        if rec and rec["type"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
L = [json.loads(l) for l in open(path)]
cnt = {t: sum(x["type"] == t for x in L) for t in ("knowledge", "reasoning", "other")}
print(f"LABEL_DONE {args.name}: labelled {n_ok} now, {len(L)} in file; {cnt}; tokens in/out "
      f"{sum(x['usage'][0] for x in L)}/{sum(x['usage'][1] for x in L)}", flush=True)
