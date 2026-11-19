"""Fine-tune gpt-4.1-mini as an IMR-outcome decision model.

Training data: outcome-blind case files from 2022-2023 (data/processed/train.jsonl),
in exactly the prompt format the decision model sees at inference
(llm.decision_messages), with the answer letter as the target. The test years
(2024-2025) are never used. Writes the fine-tuned model id to data/ft_model.txt.

Usage: python scripts/finetune.py
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from appealio import llm, triage  # noqa: E402

ROOT = llm.ROOT
TRAIN = ROOT / "data" / "processed" / "train.jsonl"
OUT = ROOT / "data" / "processed"


def example(r: dict) -> dict:
    msgs = llm.decision_messages(r["case_file"], triage.QUESTION, triage.OPTIONS, triage.SYSTEM)
    return {"messages": msgs + [{"role": "assistant", "content": "A" if r["overturned"] else "B"}]}


def main() -> None:
    rows = [json.loads(l) for l in TRAIN.open()]
    rows = [r for r in rows if not r["leak"]]
    random.Random(0).shuffle(rows)
    n_val = max(40, len(rows) // 10)
    splits = {"ft_val": rows[:n_val], "ft_train": rows[n_val:]}
    ids = {}
    for name, rs in splits.items():
        p = OUT / f"{name}.jsonl"
        with p.open("w") as f:
            for r in rs:
                f.write(json.dumps(example(r)) + "\n")
        ids[name] = llm.client().files.create(file=p.open("rb"), purpose="fine-tune").id
        print(name, len(rs), ids[name])

    job = llm.client().fine_tuning.jobs.create(
        model="gpt-4.1-mini-2025-04-14", training_file=ids["ft_train"],
        validation_file=ids["ft_val"], suffix="appealio-imr", seed=0,
        hyperparameters={"n_epochs": 3})
    print("job", job.id)
    while True:
        job = llm.client().fine_tuning.jobs.retrieve(job.id)
        print(time.strftime("%H:%M:%S"), job.status, flush=True)
        if job.status in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(60)
    if job.status == "succeeded":
        (ROOT / "data" / "ft_model.txt").write_text(job.fine_tuned_model)
        print("model", job.fine_tuned_model)
    else:
        print("error", job.error)


if __name__ == "__main__":
    main()
