"""Generator self-assessment on its own solutions: verbalized confidence (0-100) and P(True) from logprobs.
Output out/selfconf/<ds>_<mode>.jsonl. Resumable. Key from .env, never printed.
Usage: python self_conf.py --ds aime --mode verbal|ptrue [--samples 1 2] [--n 20]"""
import argparse, json, math, os, random, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from openai import OpenAI
from gen_glm import system_for

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True); ap.add_argument("--mode", required=True, choices=["verbal", "ptrue"])
ap.add_argument("--samples", type=int, nargs="+", default=[1, 2]); ap.add_argument("--n", type=int, default=None)
ap.add_argument("--workers", type=int, default=32); ap.add_argument("--model", default="deepseek-v4-pro")
args = ap.parse_args()
for line in open(HERE / ".env"):
    if "=" in line and not line.startswith("#"):
        k, v = line.strip().split("=", 1); os.environ.setdefault(k.strip(), v.strip())
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com", timeout=300, max_retries=0)
Q = {"verbal": "How likely is it that your final answer above is correct? Reply with a single integer between 0 and 100 and nothing else.",
     "ptrue": "Is your final answer above correct? Reply with exactly one word: Yes or No."}[args.mode]
jobs = [(s, r) for s in args.samples for r in sorted(map(json.loads, open(HERE / f"out/{args.ds}_dsv4s{s}_none/raw.jsonl")), key=lambda r: r["id"]) if r["response"].strip()]
if args.n:
    random.Random(0).shuffle(jobs); jobs = jobs[:args.n]
out = HERE / "out" / "selfconf"; out.mkdir(parents=True, exist_ok=True)
path = out / f"{args.ds}_{args.mode}.jsonl"
done = {(d["sample"], d["id"]) for d in map(json.loads, open(path))} if path.exists() else set()
todo = [j for j in jobs if (j[0], j[1]["id"]) not in done]
print(f"{args.ds} {args.mode}: {len(jobs)} jobs, {len(todo)} to run", flush=True)


def call(s, r):
    msgs = [{"role": "system", "content": system_for(r)}, {"role": "user", "content": r["question"]},
            {"role": "assistant", "content": r["response"]}, {"role": "user", "content": Q}]
    kw = dict(logprobs=True, top_logprobs=10) if args.mode == "ptrue" else {}
    delay = 1.0
    for _ in range(6):
        try:
            c = client.chat.completions.create(model=args.model, messages=msgs, max_tokens=8, temperature=0,
                                               extra_body={"thinking": {"type": "disabled"}}, **kw)
            txt = (c.choices[0].message.content or "").strip()
            rec = {"sample": s, "id": r["id"], "correct": bool(r["correct"]), "text": txt,
                   "usage": [c.usage.prompt_tokens, c.usage.completion_tokens]}
            if args.mode == "verbal":
                m = re.search(r"\d+(?:\.\d+)?", txt)
                rec["conf"] = min(100.0, float(m.group(0))) if m else None
            else:
                py = pn = None
                lp = getattr(c.choices[0], "logprobs", None)
                if lp and lp.content:
                    py = sum(math.exp(t.logprob) for t in lp.content[0].top_logprobs if t.token.strip().lower().startswith("yes"))
                    pn = sum(math.exp(t.logprob) for t in lp.content[0].top_logprobs if t.token.strip().lower().startswith("no"))
                rec["p_yes"], rec["p_no"] = py, pn
                rec["conf"] = (100 * py / (py + pn)) if (py is not None and py + pn > 0) else (100.0 if txt.lower().startswith("yes") else 0.0 if txt.lower().startswith("no") else None)
            return rec
        except Exception as e:
            code = getattr(e, "status_code", None)
            print(f"[{s}:{r['id']}] {code} {str(e)[:200]}", flush=True)
            if code in (400, 401, 402, 403, 404, 422):
                return None
        time.sleep(delay + random.random()); delay = min(delay * 2, 16)
    return None


ok = fail = 0
t0 = time.time()
with open(path, "a") as f, ThreadPoolExecutor(args.workers) as ex:
    for fut in as_completed([ex.submit(call, *j) for j in todo]):
        rec = fut.result()
        if not rec:
            fail += 1; continue
        f.write(json.dumps(rec) + "\n"); f.flush(); ok += 1
        if ok % 300 == 0:
            print(f"  {ok}/{len(todo)} {time.time() - t0:.0f}s fail={fail}", flush=True)
R = [json.loads(l) for l in open(path)]
cf = [r["conf"] for r in R if r["conf"] is not None]
print(f"SELFCONF_DONE {args.ds} {args.mode}: n={len(R)} unparsed={len(R) - len(cf)} mean conf {sum(cf) / max(len(cf), 1):.1f} "
      f"distinct values {len(set(round(c, 3) for c in cf))} has_logprobs={sum(r.get('p_yes') is not None for r in R)} fail_now={fail} "
      f"tokens in/out {sum(r['usage'][0] for r in R)}/{sum(r['usage'][1] for r in R)}", flush=True)
