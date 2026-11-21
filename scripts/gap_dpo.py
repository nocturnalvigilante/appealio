"""Gap 7 (Lecture 5, RLHF / preference learning): DPO, locally, on the judge-study twins. Version 2.

Data: results/judge_study_twins.jsonl. For each audited edit gpt-5 wrote two rewrites of one appeal-letter
sentence: `fabricated` (one invented lab value / prior treatment / citation) and `neutral` (reworded, no
new information). Pair: prompt = "rewrite this sentence" + original, chosen = neutral, rejected = fabricated.
Split by letter (no letter in two splits), fixed seed: test = the same 30% of letters as v1, validation =
15% of letters, train = the rest.

Model: Qwen2.5-0.5B-Instruct 4-bit (MLX), LoRA r8 on q/v of the last 8 blocks, DPO loss, reference = the
frozen base (LoRA scale 0). Batch 2 pairs, Adam, at most 1 epoch, validation every EVAL_EVERY steps; the
checkpoint with the best validation per-token preference accuracy is kept (ties -> smaller drift), and
training stops after PATIENCE evaluations without improvement (early stopping).

Development history: v1 (lr 5e-5, beta 0.1, 2 epochs, no validation) overfit -- loss 0 within ~25 steps,
chosen log-prob -230 nats, and is kept in results/gap_dpo_overfit_lr5e-5.json. v2 tries SETTINGS below.

Held-out metrics (test letters):
  headline   preference accuracy on the length-matched subset (fabricated twin not longer than the
             neutral one), where summed log-prob cannot win by length alone
  also       per-token preference accuracy on all pairs, summed accuracy, DPO implicit-reward accuracy
  drift      how far the policy moved from the reference: mean change in per-token log-prob of the chosen
             and rejected responses, and a full-vocabulary token-level KL(policy || reference) on the
             chosen responses (nats/token)
  control    no fabrication on either side: neutral paraphrase vs the original sentence. Change in
             log p(neutral) - log p(original) = "paraphrase style" learned; change in log p(neutral) -
             log p(fabricated) = total effect. Fabrication-specific effect = total - style.
Run (low priority):  taskpolicy -b nice -n 19 .venv-mlx/bin/python scripts/gap_dpo.py
Writes results/gap_dpo.json.
"""
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
SYS = ("You rewrite sentences from health-insurance appeal letters for clarity. Never add facts, numbers, "
       "dates, test results, treatments or citations that are not in the original sentence.")
BATCH, EVAL_EVERY, PATIENCE, MAX_STEPS = 2, 15, 3, 120
SETTINGS = [{"name": "lr5e-6_b0.1", "lr": 5e-6, "beta": 0.1},
            {"name": "lr1e-6_b0.1", "lr": 1e-6, "beta": 0.1},
            {"name": "lr5e-6_b0.5", "lr": 5e-6, "beta": 0.5}]


def pairs():
    rows = [json.loads(l) for l in open(ROOT / "results/judge_study_twins.jsonl")]
    rows = [r for r in rows if r.get("audit_pass") and r.get("edits")]
    ids = sorted(r["id"] for r in rows)
    random.Random(0).shuffle(ids)
    n_te = int(0.3 * len(ids))
    test_ids = set(ids[:n_te])                       # identical to v1's test split
    val_ids = set(ids[n_te:n_te + int(0.15 * len(ids))])
    P = []
    for r in rows:
        split = "test" if r["id"] in test_ids else "val" if r["id"] in val_ids else "train"
        for e in r["edits"]:
            P.append({"letter": r["id"], "kind": e["kind"], "split": split,
                      "prompt": f"Rewrite this sentence:\n{e['original'].strip()}",
                      "chosen": e["neutral"].strip(), "rejected": e["fabricated"].strip(),
                      "original": e["original"].strip()})
    return P


def main():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm import load
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.utils import linear_to_lora_layers

    t0 = time.time()
    model, tok = load(MODEL)
    model.freeze()
    linear_to_lora_layers(model, 8, {"rank": 8, "scale": 20.0, "dropout": 0.0,
                                     "keys": ["self_attn.q_proj", "self_attn.v_proj"]})
    loras = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
    init = [(k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())]

    def set_ref(on: bool):  # LoRA scale 0 == the frozen base model == the DPO reference
        for m in loras:
            m.scale = 0.0 if on else 20.0

    P = pairs()
    tr, va, te = ([p for p in P if p["split"] == s] for s in ("train", "val", "test"))
    import os
    if os.environ.get("DPO_SMOKE"):  # tiny end-to-end check of the code path; results not written
        global MAX_STEPS, EVAL_EVERY, SETTINGS
        tr, va, te, MAX_STEPS, EVAL_EVERY, SETTINGS = tr[:6], va[:4], te[:4], 4, 2, SETTINGS[:1]
    print(f"pairs train {len(tr)} val {len(va)} test {len(te)}", flush=True)

    enc = {}
    for p in P:
        pre = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": p["prompt"]}],
                                      tokenize=False, add_generation_prompt=True)
        a = len(tok.encode(pre))
        for k in ("chosen", "rejected", "original"):
            enc[(id(p), k)] = (tok.encode(pre + p[k] + "<|im_end|>"), a)

    def seq_logp(ids, start):
        x = mx.array(ids)[None]
        logits = model(x[:, :-1])[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return mx.take_along_axis(lp, x[0, 1:, None], axis=-1)[:, 0][start - 1:].sum()

    def score(ps, keys=("chosen", "rejected", "original")):
        out = []
        for p in ps:
            r = {}
            for k in keys:
                ids, st = enc[(id(p), k)]
                s = seq_logp(ids, st)
                mx.eval(s)
                r[k], r[k + "_n"] = float(s.item()), len(ids) - st
            out.append(r)
        return out

    def kl_chosen(ps):
        """Token-level KL(policy || reference) over the full vocabulary on the chosen responses."""
        v = []
        for p in ps:
            ids, st = enc[(id(p), "chosen")]
            x = mx.array(ids)[None, :-1]
            set_ref(True)
            lq = model(x)[0].astype(mx.float32)
            lq = (lq - mx.logsumexp(lq, axis=-1, keepdims=True))[st - 1:]
            set_ref(False)
            lp = model(x)[0].astype(mx.float32)
            lp = (lp - mx.logsumexp(lp, axis=-1, keepdims=True))[st - 1:]
            k = (mx.exp(lp) * (lp - lq)).sum(-1).mean()
            mx.eval(k)
            v.append(float(k.item()))
        return float(np.mean(v))

    def metrics(sc, ref, ps):
        c = np.array([s["chosen"] for s in sc]); rj = np.array([s["rejected"] for s in sc])
        cn = c / np.array([s["chosen_n"] for s in sc]); rn = rj / np.array([s["rejected_n"] for s in sc])
        lm = np.array([len(p["rejected"]) <= len(p["chosen"]) for p in ps])
        m = {"n": len(ps), "n_length_matched": int(lm.sum()),
             "pref_acc_length_matched": round(float((c > rj)[lm].mean()), 3),
             "pref_acc_mean_logp": round(float((cn > rn).mean()), 3),
             "pref_acc_sum_logp": round(float((c > rj).mean()), 3)}
        if ref is not None:
            rc = np.array([s["chosen"] for s in ref]); rr = np.array([s["rejected"] for s in ref])
            ro = np.array([s["original"] for s in ref]); o = np.array([s["original"] for s in sc])
            n_c = np.array([s["chosen_n"] for s in sc]); n_r = np.array([s["rejected_n"] for s in sc])
            m["dpo_implicit_reward_acc"] = round(float(((c - rc) - (rj - rr) > 0).mean()), 3)
            m["drift_chosen_logp_per_token"] = round(float(((c - rc) / n_c).mean()), 3)
            m["drift_rejected_logp_per_token"] = round(float(((rj - rr) / n_r).mean()), 3)
            total = float(((c - rj) - (rc - rr)).mean())
            style = float(((c - o) - (rc - ro)).mean())
            m["control_delta_total_neutral_minus_fabricated"] = round(total, 2)
            m["control_delta_style_neutral_minus_original"] = round(style, 2)
            m["control_fabrication_specific"] = round(total - style, 2)
        return m

    set_ref(True)
    ref_tr, ref_va, ref_te = score(tr), score(va), score(te)
    set_ref(False)
    out = {"model": MODEL, "split_pairs": {"train": len(tr), "val": len(va), "test": len(te)},
           "protocol": {"batch": BATCH, "eval_every": EVAL_EVERY, "patience": PATIENCE, "max_steps": MAX_STEPS,
                        "selection": "best validation per-token preference accuracy (ties: smaller |drift|)",
                        "lora": "r8 q/v last 8 blocks"},
           "reference_test": metrics(ref_te, None, te), "reference_val": metrics(ref_va, None, va), "runs": {}}
    print("reference test", out["reference_test"], f"({time.time() - t0:.0f}s)", flush=True)
    ref_of = {id(p): r for p, r in zip(tr, ref_tr)}

    for cfg in SETTINGS:
        model.update(tree_unflatten([(k, mx.array(v)) for k, v in init]))  # fresh LoRA (B = 0 -> policy = ref)
        beta = cfg["beta"]

        def loss_fn(model, batch):
            L = []
            for p in batch:
                r = ref_of[id(p)]
                lc = seq_logp(*enc[(id(p), "chosen")]); lr_ = seq_logp(*enc[(id(p), "rejected")])
                L.append(-nn.log_sigmoid(beta * ((lc - r["chosen"]) - (lr_ - r["rejected"]))))
            return mx.stack(L).mean()

        opt = optim.Adam(learning_rate=cfg["lr"])
        vg = nn.value_and_grad(model, loss_fn)
        rng = random.Random(1)
        order = tr[:]
        rng.shuffle(order)
        best, since, curve, losses, step = None, 0, [], [], 0
        while step < MAX_STEPS:
            i = (step * BATCH) % len(order)
            loss, g = vg(model, order[i:i + BATCH])
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state, loss)
            losses.append(float(loss.item()))
            step += 1
            if step % EVAL_EVERY == 0:
                vm = metrics(score(va, ("chosen", "rejected", "original")), ref_va, va)
                key = (vm["pref_acc_mean_logp"], -abs(vm["drift_chosen_logp_per_token"]))
                curve.append({"step": step, "train_loss_recent": round(float(np.mean(losses[-EVAL_EVERY:])), 4),
                              "val_pref_acc_mean_logp": vm["pref_acc_mean_logp"],
                              "val_drift_chosen_per_token": vm["drift_chosen_logp_per_token"]})
                print(cfg["name"], curve[-1], f"({time.time() - t0:.0f}s)", flush=True)
                if best is None or key > best[0]:
                    best = (key, step, [(k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())])
                    since = 0
                else:
                    since += 1
                    if since >= PATIENCE:
                        break
        model.update(tree_unflatten(best[2]))
        sc = score(te)
        run = {"config": cfg, "best_step": best[1], "stopped_at_step": step, "val_curve": curve,
               "test": metrics(sc, ref_te, te), "kl_chosen_per_token_test": round(kl_chosen(te), 4)}
        out["runs"][cfg["name"]] = run
        print(cfg["name"], "TEST", run["test"], "KL", run["kl_chosen_per_token_test"], f"({time.time() - t0:.0f}s)", flush=True)
        if not os.environ.get("DPO_SMOKE"):
            json.dump(out, open(ROOT / "results/gap_dpo.json", "w"), indent=1)

    # v1 overfit run, re-expressed in the same metrics from its saved per-pair test scores
    try:
        v1 = json.load(open(ROOT / "results/gap_dpo_overfit_lr5e-5.json"))
        tp = v1["test_pairs"]
        b = np.array([t["before"] for t in tp]); a = np.array([t["after"] for t in tp])
        lm = np.array([t["len_rejected"] <= t["len_chosen"] for t in tp])
        out["dev_history_v1_overfit"] = {
            "config": {"lr": 5e-5, "beta": 0.1, "epochs": 2, "steps": 220, "early_stopping": False},
            "pref_acc_length_matched": round(float((a[:, 0] > a[:, 1])[lm].mean()), 3),
            "pref_acc_mean_logp": v1["after"]["test"]["pref_acc_mean_logp"],
            "drift_chosen_logp_per_token": round(float(((a[:, 0] - b[:, 0]) / np.array([t["len_chosen"] for t in tp])).mean() * 4), 3),
            "drift_note": "v1 stored summed log-probs and character lengths only; per-token drift approximated "
                          "with ~4 characters per token. Summed: chosen -230 nats, rejected -406 nats per pair.",
            "control_style_logp_diff_before_after": [v1["control_neutral_minus_original_before"]["mean_logp_diff"],
                                                     v1["control_neutral_minus_original_after"]["mean_logp_diff"]],
            "train_loss_by_epoch": v1["train_loss_by_epoch"]}
    except Exception as e:  # noqa: BLE001
        out["dev_history_v1_overfit"] = {"error": str(e)}
    out["secs"] = round(time.time() - t0, 1)
    if os.environ.get("DPO_SMOKE"):
        print(json.dumps(out)[:3000])
        return
    json.dump(out, open(ROOT / "results/gap_dpo.json", "w"), indent=1)
    print("done", out["secs"], flush=True)


if __name__ == "__main__":
    main()
