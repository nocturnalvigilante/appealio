"""Local decision model: SemIf (Qwen3.5-4B, 4-bit GGUF, CPU via llama.cpp).

Runs entirely on the user's machine, so it can inspect text that must not
leave the device (residual-PHI check) and serves as a zero-cost local triage
arm. Uses the SemIf install from HW7 (pinned revision used in class).
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

HOME = Path(os.getenv("SEMIF_HOME", Path.home() / "hw7/SemIf-OpenJev"))
GGUF = HOME / "models/Qwen_Qwen3.5-4B-Q4_K_M.gguf"
MODEL, REV = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def available() -> bool:
    return GGUF.exists() and (HOME / ".venv/bin/semif-score").exists()


def score(rows: list[dict]) -> list[dict[str, float]]:
    """rows: [{id, state, question, options: {option_id: description}}] -> [{option_id: prob}]"""
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.jsonl", Path(d) / "out.jsonl"
        with inp.open("w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "state": r["state"][:6000], "question": r["question"],
                                    "options": [{"id": k, "description": v} for k, v in r["options"].items()]}) + "\n")
        subprocess.run([str(HOME / ".venv/bin/semif-score"), "--mode", "direct", "--backend", "llamacpp",
                        "--gguf", str(GGUF), "--model", MODEL, "--revision", REV,
                        "--input", str(inp), "--output", str(out)], check=True, capture_output=True)
        res = {}
        for l in out.open():
            r = json.loads(l)
            res[r["id"]] = dict(zip(r["option_ids"], r["probabilities"]))
    return [res[r["id"]] for r in rows]


PHI_Q = "Does this text still contain information that identifies a specific person?"
PHI_OPTS = {"yes": "Yes: it contains a person's name, ID number, street address, phone, email or exact date of birth.",
            "no": "No: only clinical facts, age, sex and placeholders like [NAME] remain."}


def residual_phi(texts: list[str]) -> list[float]:
    """Probability that each scrubbed text still identifies a person (runs locally)."""
    return [p["yes"] for p in score([{"id": str(i), "state": t, "question": PHI_Q, "options": PHI_OPTS}
                                     for i, t in enumerate(texts)])]
