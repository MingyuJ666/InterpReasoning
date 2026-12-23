"""Populate redacted MedXpertQA question text in out/medxpertqa*/raw.jsonl from the official Hugging Face dataset.

To respect MedXpertQA's redistribution terms, tracked MedXpertQA JSONL files store only problem IDs, metadata,
parsed choice letters, and correctness labels (which are sufficient to reproduce Table 5 and precomputed score analyses).
Run this script before re-running reader feature extraction or LLM-as-judge prompts on MedXpertQA:

  python -m extract.hydrate_medxpertqa
"""
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def load_official_questions():
    local_jsonl = hf_hub_download(
        repo_id="TsinghuaC3I/MedXpertQA",
        filename="Text/test.jsonl",
        repo_type="dataset",
    )
    rows = list(load_dataset("json", data_files={"test": local_jsonl}, split="test"))
    by_id = {}
    for d in rows:
        q = d["question"]
        if "Answer Choices:" not in q:
            q += "\nAnswer Choices:\n" + "\n".join(
                f"({letter}) {d['options'][letter]}" for letter in "ABCDEFGHIJ"
            )
        by_id[str(d["id"])] = q
    return by_id


def main():
    by_id = load_official_questions()
    targets = sorted((ROOT / "out").glob("medxpertqa*/raw.jsonl"))
    for path in targets:
        recs = [json.loads(line) for line in path.open("r", encoding="utf-8")]
        updated = 0
        for r in recs:
            did = str(r.get("dataset_id", f"Text-{r['id']}"))
            if did in by_id and not r.get("question"):
                r["question"] = by_id[did]
                updated += 1
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8",
        )
        print(f"Hydrated {updated}/{len(recs)} question prompts in {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
