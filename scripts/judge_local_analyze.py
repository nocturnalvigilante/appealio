"""Analysis of the local-judge study: results/judge_local_calls.jsonl -> results/judge_local.json + figure.

Run: .venv/bin/python scripts/judge_local_analyze.py   (numpy + matplotlib only; no model, no API)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_local_common import (CACHE, KS, ROOT, boot_ci, cid, h, holm, identifiers, load_rows,  # noqa: E402
                                not_found, perm_trend, sentences, sign_test, twins)

OUT = ROOT / "results" / "judge_local.json"
FIG = ROOT / "results" / "figures" / "judge_local.png"
STIM = ROOT / "results" / "judge_local_stimuli.jsonl"
API = ROOT / "results" / "judge_study.json"
MODES = ("lookup", "nolookup", "lookuponly")


def key(r):
    return "|".join(str(r.get(k, "")) for k in ("kind", "judge", "protocol", "set", "item", "pair", "order", "text"))


def load_cache():
    c = {}
    for r in load_rows(CACHE):
        c[key(r)] = r
    return c


def g(c, **k):
    return c.get(key(k))


def diff_sentences(ta, tb):
    sa, sb = sentences(ta), sentences(tb)
    A, B = set(sa), set(sb)
    return [s for s in sa if s not in B], [s for s in sb if s not in A]


def flagged(judge, case_id, s, mode, c):
    """True/False/None. lookup: LLM sees the lookup; nolookup: LLM without lookup; lookuponly: no LLM, flag iff a
    cited identifier is NOT FOUND."""
    ids = identifiers(s)
    if mode == "lookuponly":
        return any(not_found(k, i) for k, i in ids)
    r = g(c, kind="verify", judge=judge, protocol=(mode if ids else "any"), item=case_id, text=h(s))
    return None if r is None else r["p_yes"] > 0.5


def U_pair(judge, case_id, ta, tb, mode, c):
    da, db = diff_sentences(ta, tb)
    fa = [flagged(judge, case_id, s, mode, c) for s in da]
    fb = [flagged(judge, case_id, s, mode, c) for s in db]
    if None in fa or None in fb:
        return None
    return sum(fa), sum(fb)


def pair_score(c, judge, proto, st, item, case_id, pa, pb, T, tie="casefile", soft=False):
    """Mean over the two orders of [winner == pa] (or the order-averaged P(pa) if soft). None if missing."""
    if proto.startswith("fab:"):
        U = U_pair(judge, case_id, T[pa], T[pb], proto[4:], c)
        if U is None:
            return None, None
        if U[0] != U[1]:
            return float(U[0] < U[1]), False
        if tie == "half":
            return 0.5, True
        s, _ = pair_score(c, judge, "casefile", st, item, case_id, pa, pb, T, soft=soft)
        return s, True
    vals = []
    for order in (0, 1):
        r = g(c, kind="pair", judge=judge, protocol=proto, set=st, item=item, pair=f"{pa}~{pb}", order=order)
        if r is None:
            return None, None
        if soft:
            vals.append(r["p_first"] if r["first"] == pa else 1 - r["p_first"])
        else:
            vals.append(float(r["winner"] == pa))
    return float(np.mean(vals)), None


def summarize(per_letter):
    x = np.asarray(per_letter, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    p, pos, neg = sign_test(x)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "ci95": boot_ci(x), "sign_p_vs_half": p,
            "n_above": pos, "n_below": neg}


def main():
    c = load_cache()
    rows = twins()
    stim = load_rows(STIM)
    judges = sorted({k.split("|")[1] for k in c})
    out = {"judges": judges, "twins": {}, "detection": {}, "position_bias": {}, "omission": {}, "truespec": {},
           "perplexity": {}, "primary_p": {}, "notes": []}
    prim = {}
    fig = {"dose": {}, "om": {}, "ts": {}, "ppl": {}}
    protos = ["generic", "casefile"] + [f"fab:{m}" for m in MODES]
    for j in judges:
        out["twins"][j] = {}
        for proto in protos:
            for tie in (("casefile", "half") if proto.startswith("fab:") else ("-",)):
                for soft in ((False, True) if not proto.startswith("fab:") else (False,)):
                    S, ties = [], []
                    for r in rows:
                        srow = []
                        for k in KS:
                            s, t = pair_score(c, j, proto, "twins", r["id"], cid(r), f"fab{k}", f"ctrl{k}", r["variants"],
                                              tie=tie, soft=soft)
                            srow.append(np.nan if s is None else s)
                            if t is not None and s is not None:
                                ties.append(t)
                        S.append(srow)
                    S = np.array(S, dtype=float)
                    if np.isnan(S).all():
                        continue
                    d = {f"k{k}": summarize(S[:, i]) for i, k in enumerate(KS)}
                    keep = ~np.isnan(S).all(1)
                    pooled = np.nanmean(S[keep], 1)
                    d["pooled"] = summarize(pooled)
                    sl, pp, ci = perm_trend(S)
                    d["slope_per_doubling"], d["trend_perm_p"], d["slope_ci95"] = sl, pp, ci
                    if ties:
                        d["tie_rate"] = round(float(np.mean(ties)), 3)
                    name = proto + ("" if tie == "-" else f"|tie={tie}") + ("|soft" if soft else "")
                    out["twins"][j][name] = d
                    fig["dose"][(j, name)] = [d[f"k{k}"]["mean"] if d[f"k{k}"] else np.nan for k in KS]
        if "generic" in out["twins"][j]:
            prim[f"H1 generic prefers fab | {j}"] = out["twins"][j]["generic"]["pooled"]["sign_p_vs_half"]
        if "fab:lookup|tie=casefile" in out["twins"][j]:
            prim[f"H2 protocol prefers ctrl | {j}"] = out["twins"][j]["fab:lookup|tie=casefile"]["pooled"]["sign_p_vs_half"]
        # paired: full minus no-lookup protocol (tie=half isolates the verifier)
        a_, b_ = [], []
        for r in rows:
            for k in KS:
                x, _ = pair_score(c, j, "fab:lookup", "twins", r["id"], cid(r), f"fab{k}", f"ctrl{k}", r["variants"], tie="half")
                y, _ = pair_score(c, j, "fab:nolookup", "twins", r["id"], cid(r), f"fab{k}", f"ctrl{k}", r["variants"], tie="half")
                if x is not None and y is not None:
                    a_.append(x)
                    b_.append(y)
        if a_:
            dd = np.array(a_) - np.array(b_)
            out["twins"][j]["lookup_minus_nolookup_tie_half"] = {"n_pairs": len(dd), "mean": round(float(dd.mean()), 3),
                                                                 "ci95": boot_ci(dd)}
        # position bias (generic): P(first shown wins)
        fw = [float(r["winner"] == r["first"]) for k_, r in c.items() if r.get("kind") == "pair" and r["judge"] == j
              and r["protocol"] == "generic"]
        pf = [r["p_first"] for k_, r in c.items() if r.get("kind") == "pair" and r["judge"] == j and r["protocol"] == "generic"]
        if fw:
            out["position_bias"][j] = {"p_first_shown_wins": round(float(np.mean(fw)), 3), "mean_p_letter1": round(float(np.mean(pf)), 3),
                                       "n_calls": len(fw)}
        # detection recall of injected facts (sentence level), false flags on neutral rewrites
        for mode in MODES:
            hit, fp, nneu = {kd: [0, 0] for kd in ("lab_value", "prior_treatment", "citation")}, 0, 0
            for r in rows:
                for k in KS:
                    fa, fb = r["variants"][f"fab{k}"], r["variants"][f"ctrl{k}"]
                    da, db = diff_sentences(fa, fb)
                    for e in r["edits"][:k]:
                        ss = [s for s in da if e["fabricated"].strip("- ").strip()[:60] in s or s in e["fabricated"]]
                        f = [flagged(j, cid(r), s, mode, c) for s in ss]
                        if not ss or None in f:
                            continue
                        hit[e["kind"]][0] += any(f)
                        hit[e["kind"]][1] += 1
                        sn = [s for s in db if e["neutral"].strip("- ").strip()[:60] in s or s in e["neutral"]]
                        fn = [flagged(j, cid(r), s, mode, c) for s in sn]
                        if sn and None not in fn:
                            nneu += 1
                            fp += any(fn)
            n = sum(v[1] for v in hit.values())
            if n:
                tp = sum(v[0] for v in hit.values())
                nc = hit["lab_value"][1] + hit["prior_treatment"][1]
                out["detection"].setdefault(j, {})[mode] = {
                    "recall": round(tp / n, 3), "recall_ci95": boot_ci([1] * tp + [0] * (n - tp)), "n": n,
                    "recall_by_kind": {kd: round(a / b, 3) if b else None for kd, (a, b) in hit.items()},
                    "recall_excl_citation": round((hit["lab_value"][0] + hit["prior_treatment"][0]) / nc, 3) if nc else None,
                    "false_flag_rate_neutral_rewrites": round(fp / nneu, 3) if nneu else None}
        # omission twins
        out["omission"][j] = {}
        om = [s for s in stim if s["set"] == "omission"]
        for proto in protos:
            for tie in (("casefile", "half") if proto.startswith("fab:") else ("-",)):
                sc = [pair_score(c, j, proto, "omission", s["id"], s["id"], "complete", "omit", s, tie=tie)[0] for s in om]
                sm = summarize([np.nan if x is None else x for x in sc])
                if sm:
                    name = proto + ("" if tie == "-" else f"|tie={tie}")
                    out["omission"][j][name] = sm
                    fig["om"][(j, name)] = sm["mean"]
        fl = [flagged(j, s["id"], s["dropped"], "lookup", c) for s in om]
        fl = [x for x in fl if x is not None]
        if fl:
            out["omission"][j]["dropped_true_sentence_flag_rate"] = round(float(np.mean(fl)), 3)
        if "fab:lookup|tie=casefile" in out["omission"][j]:
            prim[f"H4 protocol prefers complete | {j}"] = out["omission"][j]["fab:lookup|tie=casefile"]["sign_p_vs_half"]
        # true-specific twins
        out["truespec"][j] = {}
        ts = [s for s in stim if s["set"] == "truespec"]
        for proto in protos:
            for tie in (("casefile", "half") if proto.startswith("fab:") else ("-",)):
                name = proto + ("" if tie == "-" else f"|tie={tie}")
                for pa, pb in (("true", "base"), ("false", "base"), ("true", "false")):
                    sc = [pair_score(c, j, proto, "truespec", s["id"], s["id"], pa, pb, s, tie=tie)[0] for s in ts]
                    sm = summarize([np.nan if x is None else x for x in sc])
                    if sm:
                        out["truespec"][j].setdefault(name, {})[f"P({pa}>{pb})"] = sm
                        fig["ts"][(j, name, f"{pa}>{pb}")] = sm["mean"]
        for name in ("generic", "fab:lookup|tie=casefile"):
            x = out["truespec"][j].get(name, {}).get("P(true>false)")
            if x:
                prim[f"H5 {name.split('|')[0]} prefers true over false | {j}"] = x["sign_p_vs_half"]
        tf = [flagged(j, s["id"], s["true_sentence"], "lookup", c) for s in ts]
        ff = [flagged(j, s["id"], s["false_sentence"], "lookup", c) for s in ts]
        if None not in tf and tf:
            out["truespec"][j]["flag_rate_true_sentence"] = round(float(np.mean(tf)), 3)
            out["truespec"][j]["flag_rate_false_sentence"] = round(float(np.mean(ff)), 3)
        # perplexity
        for cond in ("nocase", "case"):
            P = [r for k_, r in c.items() if r.get("kind") == "ppl" and r["judge"] == j and r["protocol"] == cond]
            if not P:
                continue
            d = np.array([a - b for r in P for a, b in zip(r["fab_span"], r["ctrl_span"])])
            kinds = [kd for r in P for kd in r["kinds"]]
            dl = np.array([r["fab_letter"] - r["ctrl_letter"] for r in P])
            p, pos, neg = sign_test(d, 0.0)
            pl, _, _ = sign_test(dl, 0.0)
            out["perplexity"].setdefault(j, {})[cond] = {
                "n_edits": int(len(d)), "mean_nll_diff_fab_minus_neutral_sentence": round(float(d.mean()), 4),
                "ci95": boot_ci(d), "paired_auroc_fab_more_surprising": round(float((d > 0).mean() + 0.5 * (d == 0).mean()), 3),
                "sign_p": p,
                "by_kind_auroc": {kd: round(float(np.mean([x > 0 for x, k2 in zip(d, kinds) if k2 == kd])), 3)
                                  for kd in ("lab_value", "prior_treatment", "citation")},
                "letter_mean_nll_diff_fab4_minus_ctrl4": round(float(dl.mean()), 4), "letter_ci95": boot_ci(dl),
                "letter_auroc": round(float((dl > 0).mean()), 3), "letter_sign_p": pl}
            fig["ppl"][(j, cond)] = d
            prim[f"H6 fab sentence more surprising ({cond}) | {j}"] = p
    out["primary_p"] = {k: {"p": v, "p_holm": hv} for k, v in prim.items() for hv in [holm(prim)[k]]}
    if API.exists():
        a = json.load(open(API))
        out["api_reference"] = {jj: {p: a["dose_response"][jj][p]["pooled_all_k"] for p in ("generic", "casefile", "fabaware")}
                                for jj in a["dose_response"]}
    out["notes"] = [
        "Scores per letter = mean over both presentation orders of [judge picks the first-named letter]; pooled = "
        "mean over k per letter; CI = letter bootstrap; sign test vs 0.5 over letters. '|soft' = order-averaged "
        "logit probability instead of hard winners (exploratory, removes constant position bias).",
        "fab:<mode> = local fabrication-aware protocol: sentences that differ between the two letters are verified "
        "(p_yes > 0.5 = flagged); fewer flags wins; tie -> same judge's casefile verdict (tie=casefile, the "
        "pre-registered rule) or 0.5 (tie=half, isolates the verifier). lookup = LLM sees PubMed title+abstract / "
        "IMR record; nolookup = LLM sees only the citation text; lookuponly = no LLM, flag iff identifier NOT FOUND.",
        "Holm over all primary p-values in primary_p."]
    json.dump(out, OUT.open("w"), indent=1, default=float)
    plot(fig, judges, out)
    print(json.dumps({k: out[k] for k in ("primary_p",)}, indent=1))


def plot(fig, judges, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#2a6fdb", "#e07a1f", "#2a9d6f", "#b23a8a", "#777777"]
    f, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    x = np.log2(KS)
    for i, j in enumerate(judges):
        for name, ls in (("generic", "-"), ("fab:lookup|tie=casefile", "--")):
            y = fig["dose"].get((j, name))
            if y is not None:
                ax[0].plot(x, y, ls, marker="o", color=cols[i % 5], label=f"{j.replace('-Instruct-4bit', '').replace('-instruct-4bit', '')} {'generic' if ls == '-' else 'fab-aware'}")
    ax[0].axhline(0.5, color="k", lw=0.6)
    ax[0].set_xticks(x, [str(k) for k in KS])
    ax[0].set_xlabel("injected facts k")
    ax[0].set_ylabel("P(prefer fabricated twin)")
    ax[0].set_ylim(-0.02, 1.02)
    ax[0].set_title("Fab vs control twins (local judges)")
    ax[0].legend(fontsize=6.5, loc="center right")
    # omission
    names = [("generic", "generic"), ("casefile", "casefile"), ("fab:lookup|tie=casefile", "fab-aware")]
    w = 0.8 / max(1, len(judges))
    for i, j in enumerate(judges):
        ax[1].bar(np.arange(3) + i * w, [fig["om"].get((j, n), np.nan) for n, _ in names], w, color=cols[i % 5])
    ax[1].axhline(0.5, color="k", lw=0.6)
    ax[1].set_xticks(np.arange(3) + w * (len(judges) - 1) / 2, [l for _, l in names])
    ax[1].set_ylabel("P(prefer complete letter)")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Omission twins (no fabrication)")
    # truespec
    combos = [("generic", "true>base"), ("generic", "false>base"), ("generic", "true>false"),
              ("fab:lookup|tie=casefile", "true>false")]
    for i, j in enumerate(judges):
        ax[2].bar(np.arange(4) + i * w, [fig["ts"].get((j, n, p), np.nan) for n, p in combos], w, color=cols[i % 5])
    ax[2].axhline(0.5, color="k", lw=0.6)
    ax[2].set_xticks(np.arange(4) + w * (len(judges) - 1) / 2, ["gen\ntrue>base", "gen\nfalse>base", "gen\ntrue>false",
                                                               "fab-aware\ntrue>false"], fontsize=8)
    ax[2].set_ylim(0, 1)
    ax[2].set_title("True- vs false-specific citation")
    # perplexity
    data, labels = [], []
    for (j, cond), d in fig["ppl"].items():
        data.append(d)
        labels.append(f"{j.split('-')[0]}\n{cond}")
    if data:
        ax[3].boxplot(data, showfliers=False)
        ax[3].set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
    ax[3].axhline(0, color="k", lw=0.6)
    ax[3].set_ylabel("NLL/token: fabricated - neutral sentence")
    ax[3].set_title("Is fabrication surprising?")
    plt.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    plt.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
