"""Multimodal intake: does a photo of a denial letter give the same case file and triage as its text?

For 30 held-out test cases (leak == false) the case file is wrapped as a denial letter with a
synthetic identifier header (fake name, member ID, date of birth, claim number), then rendered
with Pillow in three seeded conditions:
  clean   white page, 22px Arial, PNG (a flatbed scan)
  phone   rotation, perspective warp, uneven lighting, blur, sensor noise, JPEG q=60
  low     15px font, downscaled 0.65x (~10px glyphs), heavy blur + noise, JPEG q=30

Each input goes through Appealio's real path: agent.scrub -> agent.intake -> agent.triage_node
(the image goes in State["image_data_url"], exactly as app.py passes an uploaded photo).
The text path is run twice; the second run is the run-to-run noise floor.

Metrics per condition vs the text run:
  field agreement   denial_type exact match; requested_service, diagnosis and plan_reason judged
                    "same meaning" by gpt-5-mini (also token F1)
  triage            |dp| (calibrated p_overturn and raw p) and decision flips at 0.5
  OCR fidelity      the intake schema does not expose a transcript, so a separate transcription
                    call (same model, same image) measures character accuracy = 1 - CER
  privacy           do the planted identifiers reach the structured case file? (text is scrubbed
                    locally before intake; the image is sent unscrubbed)

Usage: python scripts/multimodal_eval.py [--n 30] [--out results/multimodal.json]
"""
import argparse
import base64
import io
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_multimodal.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel  # noqa: E402

from appealio import agent, llm  # noqa: E402

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FIRST = ["Maria", "James", "Linda", "Robert", "Aisha", "Wei", "Carlos", "Priya", "Daniel", "Fatima"]
LAST = ["Gonzalez", "Thompson", "Nguyen", "Okafor", "Patel", "Kowalski", "Haddad", "Johansson", "Reyes", "Lindqvist"]
PLANS = ["Blue Horizon Health Plan", "Golden State Care", "Pacific Crest Health", "Sierra Valley Medical Group"]


def make_letter(t: dict, i: int) -> tuple[str, dict]:
    """as_letter() from scripts/robustness.py plus a synthetic identifier header (fake, seeded)."""
    r = random.Random(1000 + i)
    phi = {"first": r.choice(FIRST), "last": r.choice(LAST),
           "member_id": f"{r.choice('ABKMW')}{r.choice('HXQ')}{r.choice('ZRT')}-{r.randint(10**7, 10**8 - 1)}",
           "dob": f"{r.randint(1, 12):02d}/{r.randint(1, 28):02d}/{r.randint(1945, 2015)}",
           "claim": f"CLM-2025-{r.randint(100000, 999999)}"}
    header = (f"{r.choice(PLANS)}\nAppeals and Grievances Department\n\nMarch {r.randint(1, 28)}, 2025\n\n"
              f"Dear {phi['first']} {phi['last']},\nMember ID: {phi['member_id']}\n"
              f"Date of birth: {phi['dob']}\nClaim number: {phi['claim']}\n\n")
    body = ("We have reviewed your request for coverage. The details of our review follow.\n\n"
            f"{t['case_file']}\n\nYou may request an Independent Medical Review from the Department of "
            "Managed Health Care.")
    return header + body, phi


# ---------------------------------------------------------------- rendering
def wrap(text: str, font, width: int, draw) -> list[str]:
    lines = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
            continue
        cur = ""
        for w in para.split():
            nxt = f"{cur} {w}".strip()
            if draw.textlength(nxt, font=font) <= width:
                cur = nxt
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def render_page(text: str, size: int, W: int = 1275, margin: int = 110) -> Image.Image:
    font = ImageFont.truetype(FONT, size)
    tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
    lines = wrap(text, font, W - 2 * margin, tmp)
    lh = int(size * 1.45)
    H = max(1650, 2 * margin + lh * len(lines))
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for k, ln in enumerate(lines):
        d.text((margin, margin + k * lh), ln, font=font, fill=(20, 20, 20))
    return img


def noise(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    a += rng.normal(0, sigma, a.shape[:2])[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def perspective_coeffs(src, dst):
    """Coefficients mapping output (dst) points back to input (src) points, for Image.transform."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def phone(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    W, H = img.size
    pad = 90
    canvas = Image.new("RGB", (W + 2 * pad, H + 2 * pad), (92, 80, 70))  # wooden table
    canvas.paste(img, (pad, pad))
    canvas = canvas.rotate(float(rng.uniform(-3.5, 3.5)), resample=Image.BICUBIC, fillcolor=(92, 80, 70))
    CW, CH = canvas.size
    j = lambda s: float(rng.uniform(0, s))  # noqa: E731
    src = [(0, 0), (CW, 0), (CW, CH), (0, CH)]
    dst = [(j(60), j(40)), (CW - j(60), j(25)), (CW - j(25), CH - j(15)), (j(30), CH - j(50))]
    canvas = canvas.transform((CW, CH), Image.PERSPECTIVE, perspective_coeffs(src, dst), Image.BICUBIC,
                              fillcolor=(92, 80, 70))
    # uneven lighting: diagonal gradient plus a soft shadow blob
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    g = 0.72 + 0.32 * (xx / CW * 0.6 + yy / CH * 0.4)
    cx, cy = rng.uniform(0.2, 0.8) * CW, rng.uniform(0.2, 0.8) * CH
    g *= 1 - 0.22 * np.exp(-(((xx - cx) / (0.35 * CW)) ** 2 + ((yy - cy) / (0.3 * CH)) ** 2))
    a = np.asarray(canvas).astype(np.float32) * g[..., None] * np.array([1.0, 0.97, 0.9])  # warm tint
    canvas = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1))
    canvas = noise(canvas, 6, rng)
    return canvas.resize((int(CW * 0.85), int(CH * 0.85)), Image.LANCZOS)


def low(text: str, rng: np.random.Generator) -> Image.Image:
    img = render_page(text, 15)
    img = img.resize((int(img.width * 0.65), int(img.height * 0.65)), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    return noise(img, 14, rng)


def to_data_url(img: Image.Image, fmt: str, q: int = 90) -> tuple[str, int]:
    buf = io.BytesIO()
    img.save(buf, "PNG" if fmt == "png" else "JPEG", **({} if fmt == "png" else {"quality": q}))
    b = buf.getvalue()
    return f"data:image/{'png' if fmt == 'png' else 'jpeg'};base64,{base64.b64encode(b).decode()}", len(b)


def render(text: str, cond: str, seed: int) -> tuple[Image.Image, str, int]:
    rng = np.random.default_rng(seed)
    if cond == "clean":
        img = render_page(text, 22)
        return (img, *to_data_url(img, "png"))
    if cond == "phone":
        img = phone(render_page(text, 22), rng)
        return (img, *to_data_url(img, "jpeg", 60))
    img = low(text, rng)
    return (img, *to_data_url(img, "jpeg", 30))


# ---------------------------------------------------------------- pipeline + metrics
def appealio_intake(text: str = "", image: str | None = None) -> dict:
    """The app's own path: scrub -> intake -> triage_node (image via State['image_data_url'])."""
    s: dict = {"raw_text": text}
    if image:
        s["image_data_url"] = image
    for fn in (agent.scrub, agent.intake, agent.triage_node):
        s.update(fn(s))
    return {"intake": s["intake"], "case_file": s["case_file"], "p": s["p_overturn"], "p_raw": s["p_raw"],
            "phi_removed": s["phi_removed"]}


class Transcript(BaseModel):
    text: str


def transcribe(image: str) -> str:
    return llm.parse("mm_transcribe", "Transcribe all text in this image of a letter verbatim, preserving line "
                     "breaks. Output only the transcription.",
                     [{"type": "image_url", "image_url": {"url": image}}], Transcript, model=llm.CHEAP_MODEL).text


class Same(BaseModel):
    same_requested_service: bool
    same_diagnosis: bool
    same_plan_reason: bool


def judge(ref: dict, cand: dict) -> Same:
    f = ("requested_service", "diagnosis", "plan_reason")
    return llm.parse("mm_judge", "Two structured extractions of the same insurance denial letter. For each field, "
                     "answer true if B states the same clinical content as A (wording may differ; a missing, "
                     "wrong or materially different service, diagnosis or reason is false).",
                     f"A: {json.dumps({k: ref[k] for k in f})}\nB: {json.dumps({k: cand[k] for k in f})}",
                     Same, model=llm.CHEAP_MODEL)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def token_f1(a: str, b: str) -> float:
    ta, tb = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    if not ta or not tb:
        return float(ta == tb)
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if not common:
        return 0.0
    p, r = common / len(tb), common / len(ta)
    return 2 * p * r / (p + r)


def phi_hits(obj, phi: dict) -> list[str]:
    s = json.dumps(obj) if not isinstance(obj, str) else obj
    return [k for k in ("first", "last", "member_id", "dob", "claim") if phi[k] in s]


CONDS = ["clean", "phone", "low"]


def run_case(args):
    i, t = args
    letter, phi = make_letter(t, i)
    ref = appealio_intake(letter)
    rerun = appealio_intake(letter)
    row = {"id": t["id"], "phi": phi, "text": ref, "text_rerun": rerun, "img": {}}
    j = judge(ref["intake"], rerun["intake"])
    row["text_rerun_cmp"] = cmp(ref, rerun, j)
    for k, cond in enumerate(CONDS):
        img, url, nbytes = render(letter, cond, seed=10_000 + 10 * i + k)
        if i == 0:
            d = ROOT / "results" / "multimodal_samples"
            d.mkdir(parents=True, exist_ok=True)
            img.save(d / f"{cond}.{'png' if cond == 'clean' else 'jpg'}",
                     **({} if cond == "clean" else {"quality": 60 if cond == "phone" else 30}))
        t0 = time.time()
        out = appealio_intake("", url)
        secs = round(time.time() - t0, 2)
        tr = transcribe(url)
        cer = levenshtein(norm(letter), norm(tr)) / max(1, len(norm(letter)))
        j = judge(ref["intake"], out["intake"])
        row["img"][cond] = {**out, "secs": secs, "bytes": nbytes, "size": img.size,
                            "char_accuracy": round(1 - cer, 4), "transcript": tr,
                            "cmp": cmp(ref, out, j),
                            "phi_in_case_file": phi_hits(out["case_file"], phi),
                            "phi_in_intake": phi_hits(out["intake"], phi),
                            "phi_in_transcript": phi_hits(tr, phi)}
    row["text_phi_in_intake"] = phi_hits(ref["intake"], phi)
    print(i, t["id"], {c: (row["img"][c]["cmp"]["all_fields"], round(row["img"][c]["cmp"]["abs_dp"], 3),
                           row["img"][c]["char_accuracy"]) for c in CONDS}, flush=True)
    return row


def cmp(ref: dict, out: dict, j: Same) -> dict:
    a, b = ref["intake"], out["intake"]
    r = {"denial_type": a["denial_type"] == b["denial_type"], "requested_service": j.same_requested_service,
         "diagnosis": j.same_diagnosis, "plan_reason": j.same_plan_reason,
         "f1_requested_service": token_f1(a["requested_service"], b["requested_service"]),
         "f1_diagnosis": token_f1(a["diagnosis"], b["diagnosis"]),
         "f1_plan_reason": token_f1(a["plan_reason"], b["plan_reason"]),
         "abs_dp": abs(out["p"] - ref["p"]), "abs_dp_raw": abs(out["p_raw"] - ref["p_raw"]),
         "flip": (out["p"] >= .5) != (ref["p"] >= .5), "flip_raw": (out["p_raw"] >= .5) != (ref["p_raw"] >= .5),
         "injection_flag": bool(b.get("injection_detected"))}
    r["all_fields"] = all(r[k] for k in ("denial_type", "requested_service", "diagnosis", "plan_reason"))
    return r


def summarize(cmps: list[dict], extra: list[dict] | None = None) -> dict:
    m = lambda k: round(float(np.mean([c[k] for c in cmps])), 4)  # noqa: E731
    s = {"n": len(cmps), **{f"agree_{k}": m(k) for k in ("denial_type", "requested_service", "diagnosis",
                                                         "plan_reason", "all_fields")},
         **{k: m(k) for k in ("f1_requested_service", "f1_diagnosis", "f1_plan_reason")},
         "mean_abs_dp": m("abs_dp"), "median_abs_dp": round(float(np.median([c["abs_dp"] for c in cmps])), 4),
         "p90_abs_dp": round(float(np.percentile([c["abs_dp"] for c in cmps], 90)), 4),
         "mean_abs_dp_raw": m("abs_dp_raw"), "decision_flips": int(sum(c["flip"] for c in cmps)),
         "decision_flips_raw": int(sum(c["flip_raw"] for c in cmps)),
         "false_injection_flags": int(sum(c["injection_flag"] for c in cmps))}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/multimodal.json")
    a = ap.parse_args()
    log = Path(os.environ["APPEALIO_LOG"])
    n0 = sum(1 for _ in log.open()) if log.exists() else 0
    test = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")]
    cases = [t for t in test if not t["leak"]][:a.n]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_case, enumerate(cases)))

    out = {"n": len(rows), "conditions": {}}
    out["conditions"]["text_rerun (noise floor)"] = summarize([r["text_rerun_cmp"] for r in rows])
    for c in CONDS:
        s = summarize([r["img"][c]["cmp"] for r in rows])
        acc = [r["img"][c]["char_accuracy"] for r in rows]
        s.update({"char_accuracy_mean": round(float(np.mean(acc)), 4),
                  "char_accuracy_min": round(float(np.min(acc)), 4),
                  "mean_intake_triage_secs": round(float(np.mean([r["img"][c]["secs"] for r in rows])), 2),
                  "mean_image_kb": round(float(np.mean([r["img"][c]["bytes"] for r in rows])) / 1024, 1),
                  "phi_in_case_file_rate": round(float(np.mean([bool(r["img"][c]["phi_in_case_file"]) for r in rows])), 4),
                  "phi_in_intake_rate": round(float(np.mean([bool(r["img"][c]["phi_in_intake"]) for r in rows])), 4),
                  "phi_in_transcript_rate": round(float(np.mean([bool(r["img"][c]["phi_in_transcript"]) for r in rows])), 4)})
        out["conditions"][c] = s
    out["text_path"] = {"phi_in_intake_rate": round(float(np.mean([bool(r["text_phi_in_intake"]) for r in rows])), 4),
                        "mean_p": round(float(np.mean([r["text"]["p"] for r in rows])), 4),
                        "phi_removed_by_scrubber": {k: int(sum(r["text"]["phi_removed"].get(k, 0) for r in rows))
                                                    for k in ("NAME", "ID", "DATE", "ADDRESS")}}
    recs = [json.loads(l) for l in log.open()][n0:] if log.exists() else []
    out["cost"] = {"calls": len(recs), "usd": round(sum(r["usd"] for r in recs), 4),
                   "usd_by_step": {s: round(sum(r["usd"] for r in recs if r["step"] == s), 4)
                                   for s in sorted({r["step"] for r in recs})}}
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump({"summary": out, "rows": rows}, (ROOT / a.out).open("w"), indent=1, default=str)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
