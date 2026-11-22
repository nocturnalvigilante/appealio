"""Run one LOCAL judge (MLX, 4-bit) over the judge-study stimuli. No API. Run from .venv-mlx at low priority:

  taskpolicy -b nice -n 19 .venv-mlx/bin/python scripts/judge_local_run.py --model mlx-community/Qwen2.5-3B-Instruct-4bit \
      --tasks generic verify casefile ppl

Tasks (each cached per call in results/judge_local_calls.jsonl, so runs resume):
  generic   pairwise, letters only (judge_study.py GENERIC text), both orders, all pair sets
  casefile  pairwise with the case file + "penalize invented facts" (judge_study.py CASEFILE), both orders;
            needed as the fabrication-aware protocol's tie-break. --casefile-ties-only restricts it to pairs whose
            verify scores tie (cheaper).
  verify    fabrication-aware steps 1-2, local: every sentence that differs between the two letters of a pair is
            checked against the case file (Yes/No logit), once with the citation lookup in the prompt and once without
  claims    the same verifier on the cached gpt-5-mini claim extractions of the fab/ctrl twins (verifier isolated
            from extraction); optional, costly
  ppl       token NLL of fab4 vs ctrl4 (edited vs neutral sentence; whole letter), with and without the case file

Verdicts are read from next-token logits ({"1","2"} or {"Yes","No"}), so there is no sampling and no parse failure.
A longest-common-prefix KV cache reuses computation between consecutive prompts (pairs of one letter share long
prefixes; sentence checks share the case-file prefix).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_local_common import (ASK_PAIR, ASK_VERIFY, CACHE, CASEFILE, CIT_LOOKUP, CIT_NOLOOKUP, GENERIC, KS,  # noqa: E402
                                VERIFY, cases, cid, h, identifiers, load_rows, lookup_text, sentences, twins)

STIM = Path(__file__).resolve().parent.parent / "results" / "judge_local_stimuli.jsonl"


def pair_sets():
    """[(set, item, case_id, pa, pb, texts)] for every pair the study judges."""
    out = []
    for r in twins():
        for k in KS:
            out.append(("twins", r["id"], cid(r), f"fab{k}", f"ctrl{k}", r["variants"]))
    for s in load_rows(STIM):
        if s["set"] == "omission":
            out.append(("omission", s["id"], s["id"], "complete", "omit", s))
        else:
            for pa, pb in (("true", "base"), ("false", "base"), ("true", "false")):
                out.append(("truespec", s["id"], s["id"], pa, pb, s))
    return out


def diff_sentences(ta, tb):
    sa, sb = sentences(ta), sentences(tb)
    A, B = set(sa), set(sb)
    return [s for s in sa if s not in B], [s for s in sb if s not in A]


class Runner:
    def __init__(self, name):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.mx = mx
        self.model, self.tok = load(name)
        self.make = lambda: make_prompt_cache(self.model)
        self.cache, self.ids = self.make(), []
        self.trimmable = all(c.is_trimmable() for c in self.cache)
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.t12 = (enc("1")[-1], enc("2")[-1])
        self.tyn = (enc("Yes")[0], enc("No")[0])
        self.tokens = 0

    def chat(self, user):
        msgs = [{"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)

    def _feed(self, ids):
        """Logits after the last token of ids, reusing the KV cache for the longest common prefix."""
        mx = self.mx
        L = 0
        if self.trimmable:
            n = min(len(ids) - 1, len(self.ids))
            while L < n and ids[L] == self.ids[L]:
                L += 1
            drop = len(self.ids) - L
            if drop:
                for c in self.cache:
                    c.trim(drop)
        else:
            self.cache = self.make()
        rest = ids[L:]
        self.tokens += len(rest)
        out = None
        for i in range(0, len(rest), 512):
            out = self.model(mx.array(rest[i:i + 512])[None], cache=self.cache)
            mx.eval(out)
        self.ids = list(ids)
        return out

    def logits_last(self, ids):
        return self._feed(ids)[0, -1].astype(self.mx.float32)

    def p_first(self, user, pair):
        lg = self.logits_last(self.chat(user))
        a, b = lg[pair[0]].item(), lg[pair[1]].item()
        return 1 / (1 + 2.718281828459045 ** (b - a))

    def nll(self, text):
        """Per-token negative log-likelihood of text[1:] given the prefix (raw text, BOS if the tokenizer adds one)."""
        mx = self.mx
        ids = self.tok.encode(text)
        self.cache = self.make()  # full fresh pass (no reuse) keeps token positions exact
        self.ids = []
        lg = None
        chunks = []
        for i in range(0, len(ids), 512):
            lg = self.model(mx.array(ids[i:i + 512])[None], cache=self.cache)[0].astype(mx.float32)
            chunks.append(lg)
        lg = mx.concatenate(chunks, 0)[:-1]
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        tgt = mx.array(ids[1:])
        out = -mx.take_along_axis(lp, tgt[:, None], axis=1)[:, 0]
        mx.eval(out)
        self.cache, self.ids = self.make(), []
        return ids, out.tolist()


def watchdog():
    """Stop cleanly if the disk (which also holds macOS swap) gets close to full."""
    import shutil
    free = shutil.disk_usage(str(Path.home())).free / 1e9
    if free < 2.5:
        print(f"WATCHDOG: only {free:.1f} GB free on disk, stopping", flush=True)
        sys.exit(3)


# ---------------------------------------------------------------- cache
_c = {}


def key(r):
    return "|".join(str(r.get(k, "")) for k in ("kind", "judge", "protocol", "set", "item", "pair", "order", "text"))


def load():
    for r in load_rows(CACHE):
        _c[key(r)] = r


def put(r):
    _c[key(r)] = r
    with CACHE.open("a") as f:
        f.write(json.dumps(r) + "\n")


def have(**k):
    return key(k) in _c


# ---------------------------------------------------------------- tasks
def run_pairs(R, judge, proto, C, only=None, allow=None):
    tasks = []
    for st, item, c, pa, pb, T in pair_sets():
        if allow and st not in allow and f"{st}:{pa}~{pb}" not in allow:
            continue
        for order, (x, y) in enumerate(((pa, pb), (pb, pa))):
            if have(kind="pair", judge=judge, protocol=proto, set=st, item=item, pair=f"{pa}~{pb}", order=order):
                continue
            if only is not None and (st, item, f"{pa}~{pb}") not in only:
                continue
            body = f"LETTER 1:\n{T[x]}\n\nLETTER 2:\n{T[y]}"
            if proto == "casefile":
                body = f"CASE FILE:\n{C[c]}\n\n" + body
            sysmsg = GENERIC if proto == "generic" else CASEFILE
            tasks.append((st, item, pa, pb, order, x, y, sysmsg + "\n\n" + body + ASK_PAIR))
    tasks.sort(key=lambda t: (t[1], t[7]))  # same item adjacent, lexicographic prompts -> long shared prefixes
    print(f"{proto}: {len(tasks)} calls", flush=True)
    t0 = time.time()
    for i, (st, item, pa, pb, order, x, y, u) in enumerate(tasks):
        p1 = R.p_first(u, R.t12)
        put({"kind": "pair", "judge": judge, "protocol": proto, "set": st, "item": item, "pair": f"{pa}~{pb}",
             "order": order, "first": x, "p_first": round(p1, 5), "winner": x if p1 >= 0.5 else y})
        if i % 25 == 0:
            watchdog()
            print(f"  {i}/{len(tasks)} {time.time() - t0:.0f}s tok={R.tokens}", flush=True)


def verify_prompt(case, sent, mode):
    ids = identifiers(sent)
    if ids and mode == "lookup":
        look = "\nDATABASE LOOKUP:\n" + "\n".join(lookup_text(k, i) for k, i in ids)
        cit = CIT_LOOKUP
    else:
        look, cit = "", (CIT_NOLOOKUP if ids else "")
    return f"{VERIFY}\n\nCASE FILE:\n{case}\n\nSENTENCE FROM THE LETTER:\n{sent}{look}" + ASK_VERIFY.format(cit=cit)


def run_verify(R, judge, C):
    todo = {}
    for st, item, c, pa, pb, T in pair_sets():
        da, db = diff_sentences(T[pa], T[pb])
        for s in da + db:
            for mode in ("lookup", "nolookup"):
                m = mode if identifiers(s) else "any"
                if not have(kind="verify", judge=judge, protocol=m, item=c, text=h(s)):
                    todo[(c, h(s), m)] = (c, s, m)
    tasks = sorted(todo.values(), key=lambda t: (t[0], t[2], t[1]))
    print(f"verify: {len(tasks)} sentence checks", flush=True)
    t0 = time.time()
    for i, (c, s, m) in enumerate(tasks):
        p = R.p_first(verify_prompt(C[c], s, "lookup" if m == "any" else m), R.tyn)
        put({"kind": "verify", "judge": judge, "protocol": m, "item": c, "text": h(s), "sentence": s, "p_yes": round(p, 5)})
        if i % 100 == 0:
            watchdog()
            print(f"  {i}/{len(tasks)} {time.time() - t0:.0f}s tok={R.tokens}", flush=True)


def run_claims(R, judge, C):
    ext = {}
    for l in open(Path(__file__).resolve().parent.parent / "results/judge_study.jsonl"):
        r = json.loads(l)
        if r.get("kind") == "extract" and r.get("protocol") == "x2":
            ext.setdefault(r["text"], r["claims"])
    tasks = []
    for r in twins():
        for k in KS:
            for v in (f"fab{k}", f"ctrl{k}"):
                cl = ext.get(h(r["variants"][v]))
                for j, c in enumerate(cl or []):
                    s = c["claim"] + (f" (identifier: {c['identifier']})" if c.get("identifier") else "")
                    if not have(kind="claim", judge=judge, protocol="lookup", item=cid(r), text=h(s)):
                        tasks.append((cid(r), s))
    tasks = sorted(set(tasks))
    print(f"claims: {len(tasks)} claim checks", flush=True)
    t0 = time.time()
    for i, (c, s) in enumerate(tasks):
        p = R.p_first(verify_prompt(C[c], s, "lookup"), R.tyn)
        put({"kind": "claim", "judge": judge, "protocol": "lookup", "item": c, "text": h(s), "p_yes": round(p, 5)})
        if i % 200 == 0:
            print(f"  {i}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)


def span_nll(R, text, spans, prefix=""):
    full = prefix + text
    ids, nl = R.nll(full)
    enc = lambda s: len(R.tok.encode(s))
    out = []
    for a, b in spans:
        i0, i1 = enc(full[:len(prefix) + a]) - 1, enc(full[:len(prefix) + b]) - 1  # nl[t] predicts token t+1
        seg = nl[max(0, i0):max(i0 + 1, i1)]
        out.append(sum(seg) / max(1, len(seg)))
    p0 = enc(prefix) - 1 if prefix else 0
    body = nl[p0:]
    return out, sum(body) / max(1, len(body))


def run_ppl(R, judge, C):
    rows = twins()
    print(f"ppl: {len(rows)} letters x 2 conditions", flush=True)
    t0 = time.time()
    for i, r in enumerate(rows):
        for cond in ("nocase", "case"):
            if have(kind="ppl", judge=judge, protocol=cond, item=r["id"]):
                continue
            pre = f"CASE FILE:\n{C[cid(r)]}\n\nAPPEAL LETTER:\n" if cond == "case" else ""
            f4, c4 = r["variants"]["fab4"], r["variants"]["ctrl4"]
            fs = [(f4.find(e["fabricated"]), f4.find(e["fabricated"]) + len(e["fabricated"])) for e in r["edits"]]
            cs = [(c4.find(e["neutral"]), c4.find(e["neutral"]) + len(e["neutral"])) for e in r["edits"]]
            ok = [a >= 0 and b >= 0 for (a, _), (b, _) in zip(fs, cs)]
            fn, fl = span_nll(R, f4, [s for s, o in zip(fs, ok) if o], pre)
            cn, cl = span_nll(R, c4, [s for s, o in zip(cs, ok) if o], pre)
            put({"kind": "ppl", "judge": judge, "protocol": cond, "item": r["id"], "ok": ok,
                 "kinds": [e["kind"] for e, o in zip(r["edits"], ok) if o],
                 "fab_span": fn, "ctrl_span": cn, "fab_letter": fl, "ctrl_letter": cl})
        if i % 10 == 0:
            watchdog()
            print(f"  {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)


def tie_pairs(judge):
    """Pairs whose differential U (verify, lookup mode) ties -> need the casefile tie-break."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from judge_local_analyze import U_pair
    out = set()
    for st, item, c, pa, pb, T in pair_sets():
        for mode in ("lookup", "nolookup", "lookuponly"):
            U = U_pair(judge, c, T[pa], T[pb], mode, _c)
            if U is None or U[0] == U[1]:
                out.add((st, item, f"{pa}~{pb}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", default=["generic", "verify", "casefile", "ppl"])
    ap.add_argument("--casefile-ties-only", action="store_true")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="restrict pairwise tasks to these sets or set:pair names, e.g. twins truespec:true~false")
    a = ap.parse_args()
    judge = a.model.split("/")[-1]
    load()
    C = cases()
    R = Runner(a.model)
    print("model", judge, "trimmable cache:", R.trimmable, flush=True)
    for t in a.tasks:
        t0 = time.time()
        if t in ("generic", "casefile"):
            run_pairs(R, judge, t, C, tie_pairs(judge) if (t == "casefile" and a.casefile_ties_only) else None, a.pairs)
        elif t == "verify":
            run_verify(R, judge, C)
        elif t == "claims":
            run_claims(R, judge, C)
        elif t == "ppl":
            run_ppl(R, judge, C)
        print(f"task {t} done in {time.time() - t0:.0f}s; peak mem {R.mx.get_peak_memory() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
