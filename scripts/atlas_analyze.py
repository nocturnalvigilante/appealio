"""Analyse the Wrongful-Denial Atlas (RQ1-RQ3) and its validation.

Reads data/atlas/atlas.parquet (scripts/atlas_build.py merge), the blind hand labels
(data/atlas/hand_labels.tsv) and the second-family extraction (data/atlas/cross_*.jsonl).
Writes results/atlas.json, docs/data/atlas.json, data/atlas/playbook.json and
results/figures/atlas_*.png. No model calls.

The Findings are written after the decision, so every quantity here is descriptive:
"what reviewers wrote when they overturned", never "what predicts an overturn".
"""
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from appealio.atlas import PRO_PATIENT, PRO_PLAN, TAXONOMY_VERSION  # noqa: E402

A = ROOT / "data" / "atlas"
FIG = ROOT / "results" / "figures"
RNG = np.random.default_rng(57200)

# palette: reference categorical order (dataviz skill), light surface
BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})

FOCUS = ["glp1_weight_loss", "glp1_diabetes", "mh_level_of_care", "autism_aba", "gender_affirming",
         "oncology_drug", "oncology_radiation", "genetic_testing", "immunology_biologic", "other_specialty_drug",
         "imaging_diagnostics", "pain_procedures", "dme_devices", "post_acute_care", "reconstructive_cosmetic"]
LABEL = {"glp1_weight_loss": "GLP-1 for weight", "glp1_diabetes": "GLP-1 for diabetes",
         "mh_level_of_care": "Mental-health level of care", "autism_aba": "Autism (ABA etc.)",
         "gender_affirming": "Gender-affirming care", "oncology_drug": "Cancer drugs",
         "oncology_radiation": "Cancer radiation (incl. proton)", "genetic_testing": "Genetic testing",
         "immunology_biologic": "Immunology biologics", "other_specialty_drug": "Other specialty drugs",
         "imaging_diagnostics": "Imaging & diagnostics", "pain_procedures": "Pain procedures",
         "dme_devices": "DME & devices", "post_acute_care": "Post-acute (SNF, home health)",
         "reconstructive_cosmetic": "Reconstructive / cosmetic"}

BRAND = {"wegovy": "semaglutide", "ozempic": "semaglutide", "rybelsus": "semaglutide", "zepbound": "tirzepatide",
         "mounjaro": "tirzepatide", "saxenda": "liraglutide", "victoza": "liraglutide", "humira": "adalimumab",
         "keytruda": "pembrolizumab", "harvoni": "ledipasvir/sofosbuvir", "mavyret": "glecaprevir/pibrentasvir",
         "epclusa": "sofosbuvir/velpatasvir", "repatha": "evolocumab", "prolia": "denosumab",
         "botox": "onabotulinumtoxina", "proton beam radiation therapy": "proton beam therapy",
         "breast tomosynthesis": "digital breast tomosynthesis", "partial hospitalization": "partial hospitalization program",
         "skilled nursing facility care": "skilled nursing facility services",
         "skilled nursing facility level of care": "skilled nursing facility services",
         "emergency room visit": "emergency department visit", "pet/ct scan": "pet scan", "residential treatment center": "residential treatment",
         "residential treatment center services": "residential treatment",
         "residential treatment services": "residential treatment", "aba therapy": "applied behavior analysis",
         "applied behavioral analysis": "applied behavior analysis", "aba": "applied behavior analysis"}


def norm_treatment(t) -> str:
    t = re.sub(r"\s+", " ", str(t or "").lower().strip())
    t = re.sub(r"\b\d+(\.\d+)?\s*(mg|mcg|ml|units?)\b.*", "", t).strip(" ,;")
    return BRAND.get(t, t)


GL_DROP = {"OTHER", "NONE", "NONE_STATED", "N/A", "FDA", "", "NATIONAL GUIDELINES", "GUIDELINES"}
GL_MAP = {"ACE": "AACE", "CALOCUS-CASII": "CALOCUS", "AMERICAN PSYCHIATRIC ASSOCIATION": "APA"}


def clean_guidelines(lst) -> list:
    out = []
    for g in lst:
        g = GL_MAP.get(str(g).strip().upper(), str(g).strip().upper())
        if g not in GL_DROP and g not in out:
            out.append(g)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def rate(mask) -> dict:
    m = np.asarray(mask, dtype=bool)
    p, lo, hi = wilson(m.sum(), len(m))
    return {"n": int(len(m)), "k": int(m.sum()), "rate": round(p, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


def kappa_ci(a, b, B=1000):
    a, b = np.asarray(a, dtype=str), np.asarray(b, dtype=str)
    k = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else 1.0
    ks = []
    for _ in range(B):
        i = RNG.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:
            ks.append(cohen_kappa_score(a[i], b[i]))
    lo, hi = np.nanpercentile(ks, [2.5, 97.5]) if ks else (k, k)
    return {"n": int(len(a)), "agree": round(float((a == b).mean()), 3), "kappa": round(float(k), 3),
            "kappa_lo": round(float(lo), 3), "kappa_hi": round(float(hi), 3)}


def _logit(X: np.ndarray, y: np.ndarray, iters: int = 50):
    """Logistic regression by IRLS (Newton). Returns coefficients, standard errors and Wald p-values."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p) + 1e-12
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    pv = 2 * stats.norm.sf(np.abs(beta / se))
    return beta, se, pv


def mantel_haenszel(tabs):
    """Pooled MH odds ratio with Robins-Breslow-Greenland 95% CI and the MH chi-square test."""
    R = S = PR = PS_QR = QS = 0.0
    num = var = 0.0
    for t in tabs:
        a, b, c, d = t.ravel()
        n = a + b + c + d
        if n < 2:
            continue
        r, s_ = a * d / n, b * c / n
        P, Q = (a + d) / n, (b + c) / n
        R += r; S += s_; PR += P * r; PS_QR += P * s_ + Q * r; QS += Q * s_
        m1, n1 = a + c, a + b
        e = n1 * m1 / n
        num += a - e
        var += n1 * (n - n1) * m1 * (n - m1) / (n * n * (n - 1))
    orr = R / S
    v = PR / (2 * R * R) + PS_QR / (2 * R * S) + QS / (2 * S * S)
    lo, hi = np.exp(np.log(orr) - 1.96 * np.sqrt(v)), np.exp(np.log(orr) + 1.96 * np.sqrt(v))
    chi = (abs(num) - 0.5) ** 2 / var if var > 0 else 0.0
    return orr, lo, hi, float(stats.chi2.sf(chi, 1))


def logit_trend(df, y, extra=None):
    """Logistic regression of y on (year-2015) [+ covariates]; returns OR per year with 95% CI."""
    X = pd.DataFrame({"year": df["ReportYear"] - 2015})
    if extra is not None:
        X = pd.concat([X, extra.loc[df.index]], axis=1)
    X.insert(0, "const", 1.0)
    beta, ses, pv = _logit(X.astype(float).values, df[y].astype(float).values)
    b, se = beta[1], ses[1]
    return {"or_per_year": round(float(np.exp(b)), 4), "lo": round(float(np.exp(b - 1.96 * se)), 4),
            "hi": round(float(np.exp(b + 1.96 * se)), 4), "p": float(pv[1]), "n": int(len(df))}


def boot_median_diff(a, b, B=2000):
    a, b = np.asarray(a), np.asarray(b)
    d = [np.median(RNG.choice(a, len(a))) - np.median(RNG.choice(b, len(b))) for _ in range(B)]
    return round(float(np.median(a) - np.median(b)), 2), round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)


# --------------------------------------------------------------------------- text-grounding guards
# Added after the hand-label comparison showed two systematic extractor errors (ATLAS.md section 3.2):
#  (1) fda_status / cc_fda filled from world knowledge when the Findings never mention the FDA;
#  (2) plan_rationale inferred from the IMR type or the reviewer's framing when the Findings never say why
#      the plan denied. Both are now allowed only when the text contains the corresponding statement.
FDA_RX = re.compile(r"\bFDA\b|Food and Drug", re.I)
PLAN_RX = re.compile(r"(health plan|the plan)\s+(has\s+|had\s+)?(denied|determined|indicated|stated)|denied (this|the) "
                     r"(request|service)|denial (was )?based|plan.{0,40}denied.{0,80}(indicating|stating|on the basis|because|as )", re.I)
_FINDINGS = None


def findings() -> dict:
    global _FINDINGS
    if _FINDINGS is None:
        raw = pd.read_csv(ROOT / "data" / "raw" / "imr.csv", usecols=["Findings"])
        _FINDINGS = {f"r{i:05d}": str(t) for i, t in raw.Findings.items()}
    return _FINDINGS


def guard(rec: dict, key: str) -> dict:
    t = findings()[key]
    r = dict(rec)
    if not FDA_RX.search(t):
        r["fda_status"], r["cc_fda"] = "not_mentioned", False
    if not PLAN_RX.search(t):
        r["plan_rationale"], r["plan_rationale_explicit"] = "not_stated", False
    return r


# --------------------------------------------------------------------------- load
def load() -> pd.DataFrame:
    df = pd.read_parquet(A / "atlas.parquet")
    df = df[df["verdict"].notna()].copy()
    df["fda_status_raw"], df["plan_rationale_raw"] = df.fda_status, df.plan_rationale
    g = pd.DataFrame([guard(r, k) for k, r in zip(df.key, df[["fda_status", "cc_fda", "plan_rationale",
                                                              "plan_rationale_explicit"]].to_dict("records"))], index=df.index)
    df[g.columns] = g
    df["treatment_n"] = df["treatment"].map(norm_treatment)
    df["guideline_bodies"] = df["guideline_bodies"].map(clean_guidelines)
    df["reasons_all"] = [[d] + [x for x in o if x not in ("none_stated", d)] for d, o in zip(df.decisive_reason, df.other_reasons)]
    ov = df["overturned"]
    rp = df["reasoning_present"]
    for c in ("cc_fda", "cc_guideline", "cc_step"):
        df[c + "_m"] = df[c] & ov & rp          # flags only count on official overturns with reasoning
    df["cc_any"] = df.cc_fda_m | df.cc_guideline_m | df.cc_step_m
    df["cc_strict"] = df.cc_fda_m | df.cc_guideline_m   # FDA label or named guideline (no step-therapy-only)
    df["guideline_cited"] = df["guideline_bodies"].map(len) > 0
    df["fda_on_label"] = df["fda_status"] == "approved_for_indication"
    df["failed_prior"] = df["reasons_all"].map(lambda r: "failed_prior_treatments" in r)
    df["studies_cited"] = df["n_studies_cited"] > 0
    df["year_bin"] = pd.cut(df.ReportYear, [2000, 2006, 2011, 2015, 2019, 2022, 2026],
                            labels=["01-06", "07-11", "12-15", "16-19", "20-22", "23-26"])
    df["stratum"] = df.TreatmentCategory.astype(str) + "|" + df.Type + "|" + df.year_bin.astype(str)
    return df


# --------------------------------------------------------------------------- validation
FIELDS = ["verdict", "area", "plan_rationale", "decisive_reason", "fda_status", "cc_fda", "cc_guideline",
          "cc_step", "cc_any", "reasoning_present", "direction"]


def _direction(r):
    return "pro_patient" if r in PRO_PATIENT else "pro_plan" if r in PRO_PLAN else "neither"


def _prep(rec: dict) -> dict:
    r = dict(rec)
    for c in ("cc_fda", "cc_guideline", "cc_step", "reasoning_present"):
        r[c] = bool(int(r[c])) if isinstance(r[c], (str, int, np.integer)) else bool(r[c])
    r["cc_any"] = r["cc_fda"] or r["cc_guideline"] or r["cc_step"]
    r["direction"] = _direction(r["decisive_reason"])
    return r


def validation(df: pd.DataFrame) -> dict:
    full = pd.read_parquet(A / "atlas.parquet").set_index("key")
    ext = {k: _prep(full.loc[k].to_dict()) for k in full.index if pd.notna(full.loc[k, "verdict"])}
    det = full["overturned"].to_dict()

    def mask_cc(r, k):  # same masking as the analysis: flags only on official overturns
        if not det[k]:
            r["cc_fda"] = r["cc_guideline"] = r["cc_step"] = r["cc_any"] = False
        return r
    hand = pd.read_csv(A / "hand_labels.tsv", sep="\t", dtype=str).set_index("key")
    H = {k: mask_cc(_prep(r.to_dict()), k) for k, r in hand.iterrows()}
    E_raw = {k: mask_cc(dict(v), k) for k, v in ext.items()}
    E = {k: mask_cc(_prep(guard(v, k)), k) for k, v in ext.items()}
    cross_files = sorted(A.glob("cross_*.jsonl"))
    G = {}
    if cross_files:
        for l in cross_files[0].open():
            r = json.loads(l)
            G[r["key"]] = mask_cc(_prep(guard(r["rec"], r["key"])), r["key"])

    def compare(X, Y, keys):
        out = {}
        for f in FIELDS:
            a = [str(X[k][f]) for k in keys]
            b = [str(Y[k][f]) for k in keys]
            out[f] = kappa_ci(a, b)
        # treatment name: normalized exact or token overlap
        tm = [len(set(re.findall(r"[a-z0-9]+", norm_treatment(X[k]["treatment"]))) &
                  set(re.findall(r"[a-z0-9]+", norm_treatment(Y[k]["treatment"])))) > 0 for k in keys]
        out["treatment_token_match"] = round(float(np.mean(tm)), 3)
        return out

    kh = [k for k in H if k in E]
    res = {"hand_vs_extractor": compare(H, E, kh), "hand_vs_extractor_unguarded": compare(H, E_raw, kh)}
    # extractor accuracy for clear-cut, and a misclassification-corrected prevalence
    h = np.array([H[k]["cc_any"] for k in kh])
    e = np.array([E[k]["cc_any"] for k in kh])
    ov = np.array([det[k] for k in kh])
    sens = (e & h).sum() / max(h.sum(), 1)
    spec = (~e & ~h).sum() / max((~h).sum(), 1)
    res["cc_any_vs_hand"] = {"hand_positive": int(h.sum()), "extractor_positive": int(e.sum()),
                             "sensitivity": round(float(sens), 3), "specificity": round(float(spec), 3),
                             "hand_rate_among_overturns": round(float(h[ov].mean()), 3),
                             "extractor_rate_among_overturns": round(float(e[ov].mean()), 3)}
    if G:
        kg = [k for k in G if k in E]
        res["gemini_vs_extractor"] = compare(G, E, kg)
        kgh = [k for k in kh if k in G]
        res["gemini_vs_hand"] = compare(G, H, kgh)
        res["gemini_model"] = cross_files[0].stem.removeprefix("cross_").replace("_", "/", 1)
    # verdict text vs official determination (data quality + extraction sanity)
    vt = df["verdict"].map({"overturned": True, "partial": True, "upheld": False})
    m = vt.notna()
    res["verdict_vs_determination"] = {"n": int(m.sum()), "agree": round(float((vt[m] == df.overturned[m]).mean()), 4),
                                       "text_says_overturn_official_upheld": int((vt[m] & ~df.overturned[m]).sum()),
                                       "text_says_upheld_official_overturn": int((~vt[m].astype(bool) & df.overturned[m]).sum())}
    return res, sens, spec


# --------------------------------------------------------------------------- RQ1
def rq1(df):
    ov, up = df[df.overturned & df.reasoning_present], df[~df.overturned & df.reasoning_present]
    pr = df.plan_rationale.value_counts(normalize=True).round(4).to_dict()
    pr_explicit = df[df.plan_rationale_explicit].plan_rationale.value_counts(normalize=True).round(4).to_dict()
    dec_ov = ov.decisive_reason.value_counts(normalize=True).round(4).to_dict()
    dec_up = up.decisive_reason.value_counts(normalize=True).round(4).to_dict()
    any_ov = {r: round(float(ov.reasons_all.map(lambda x: r in x).mean()), 4) for r in sorted(PRO_PATIENT)}
    any_up = {r: round(float(up.reasons_all.map(lambda x: r in x).mean()), 4) for r in sorted(PRO_PLAN)}
    gb = Counter(g.upper() for l in ov.guideline_bodies for g in set(l))
    gb_up = Counter(g.upper() for l in up.guideline_bodies for g in set(l))
    return {"n": int(len(df)), "n_reasoning": int(df.reasoning_present.sum()),
            "plan_rationale_share": pr, "plan_rationale_explicit_share": int(df.plan_rationale_explicit.sum()),
            "plan_rationale_share_when_explicit": pr_explicit,
            "decisive_reason_overturns": dec_ov, "decisive_reason_upholds": dec_up,
            "reason_mentioned_overturns": any_ov, "reason_mentioned_upholds": any_up,
            "guidelines_top_overturns": gb.most_common(20), "guidelines_top_upholds": gb_up.most_common(15),
            "fda_status_overturns": ov.fda_status.value_counts(normalize=True).round(4).to_dict(),
            "panel_split_rate": rate(df.panel_split), "area_counts": df.area.value_counts().to_dict(),
            "top_treatments": df.treatment_n.value_counts().head(30).to_dict()}


# --------------------------------------------------------------------------- RQ2
def rq2(df):
    out = {}
    rp = df[df.reasoning_present]
    out["overall"] = {"cc_any_of_all": rate(rp.cc_any), "cc_any_of_overturns": rate(rp[rp.overturned].cc_any),
                      "cc_strict_of_all": rate(rp.cc_strict), "cc_strict_of_overturns": rate(rp[rp.overturned].cc_strict),
                      "cc_fda_of_overturns": rate(rp[rp.overturned].cc_fda_m),
                      "cc_guideline_of_overturns": rate(rp[rp.overturned].cc_guideline_m),
                      "cc_step_of_overturns": rate(rp[rp.overturned].cc_step_m),
                      "overturn_rate": rate(df.overturned)}
    yrs = []
    for y, g in df[df.ReportYear <= 2025].groupby("ReportYear"):
        gr = g[g.reasoning_present]
        yrs.append({"year": int(y), "n": int(len(g)), "n_reasoning": int(len(gr)),
                    "overturn": rate(g.overturned), "cc_any": rate(gr.cc_any), "cc_strict": rate(gr.cc_strict),
                    "cc_any_of_overturns": rate(gr[gr.overturned].cc_any),
                    "median_chars": int(g.findings_chars.median())})
    out["by_year"] = yrs
    t = rp[rp.ReportYear <= 2025]
    t16 = t[t.ReportYear >= 2016]   # consistent "Nature of Statutory Criteria" format era
    lc = np.log(t.findings_chars).rename("log_chars")
    typ = pd.get_dummies(t.Type, drop_first=True, dtype=float)
    out["trend"] = {
        "cc_any_2001_2025": logit_trend(t, "cc_any"),
        "cc_any_2016_2025": logit_trend(t16, "cc_any"),
        "cc_any_2016_2025_adj_length_type": logit_trend(t16, "cc_any", pd.concat([lc, typ], axis=1)),
        "cc_any_among_overturns_2016_2025": logit_trend(t16[t16.overturned], "cc_any"),
        "cc_strict_2016_2025": logit_trend(t16, "cc_strict"),
        "overturn_2016_2025": logit_trend(t16, "overturned"),
    }
    areas = []
    for a in FOCUS + sorted(set(df.area) - set(FOCUS)):
        g = rp[rp.area == a]
        if len(g) < 20:
            continue
        rec = {"area": a, "label": LABEL.get(a, a.replace("_", " ")), "n": int(len(g)),
               "overturn": rate(g.overturned), "cc_any": rate(g.cc_any), "cc_strict": rate(g.cc_strict),
               "cc_any_of_overturns": rate(g[g.overturned].cc_any),
               "years": [int(g.ReportYear.min()), int(g.ReportYear.max())],
               "top_treatments": g.treatment_n.value_counts().head(5).to_dict()}
        g16 = g[(g.ReportYear >= 2016) & (g.ReportYear <= 2025)]
        if len(g16) >= 60 and g16.cc_any.nunique() > 1:
            rec["trend_cc_any_2016_2025"] = logit_trend(g16, "cc_any")
            rec["trend_overturn_2016_2025"] = logit_trend(g16, "overturned") if g16.overturned.nunique() > 1 else None
        rec["by_year"] = {int(y): {"n": int(len(x)), "overturn": round(float(x.overturned.mean()), 3),
                                   "cc_any": round(float(x.cc_any.mean()), 3)}
                          for y, x in g.groupby("ReportYear") if len(x) >= 10}
        areas.append(rec)
    out["areas"] = areas
    return out


# --------------------------------------------------------------------------- RQ3
def mh_or(df, feature):
    tabs = []
    for _, g in df.groupby("stratum"):
        if g[feature].nunique() < 2 or g.overturned.nunique() < 2:
            continue
        a = ((g[feature]) & g.overturned).sum(); b = ((g[feature]) & ~g.overturned).sum()
        c = ((~g[feature]) & g.overturned).sum(); d = ((~g[feature]) & ~g.overturned).sum()
        tabs.append(np.array([[a, b], [c, d]], dtype=float) + 0.0)
    if not tabs:
        return None
    orr, lo, hi, p = mantel_haenszel(tabs)
    return {"or_mh": round(float(orr), 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3),
            "p": p, "strata": len(tabs),
            "n_with": int(df[feature].sum()), "overturn_with": round(float(df[df[feature]].overturned.mean()), 3),
            "overturn_without": round(float(df[~df[feature]].overturned.mean()), 3)}


def rq3(df):
    rp = df[df.reasoning_present].copy()
    for p in ["wrong_level_of_care", "experimental_investigational", "step_therapy_not_met",
              "insufficient_documentation", "plan_criteria_not_met", "cosmetic", "quantity_dose_frequency"]:
        rp["plan_" + p] = rp.plan_rationale == p
    feats = {"guideline_cited": "a named guideline/society is cited", "fda_on_label": "FDA-approved for the indication is stated",
             "failed_prior": "failed prior treatments documented", "studies_cited": "at least one study cited",
             "panel_split": "panel not unanimous",
             **{"plan_" + p: f"plan's stated reason = {p}" for p in ["wrong_level_of_care", "experimental_investigational",
                                                                     "step_therapy_not_met", "insufficient_documentation",
                                                                     "plan_criteria_not_met", "cosmetic", "quantity_dose_frequency"]}}
    assoc = {f: dict(mh_or(rp, f) or {}, label=lab) for f, lab in feats.items()}
    # playbook: what overturn reasoning looks like per area, and what upheld reasoning looks like
    play = {}
    for a, g in rp.groupby("area"):
        o, u = g[g.overturned], g[~g.overturned]
        if len(o) < 10:
            continue
        cnt = Counter(r for l in o.reasons_all for r in set(l) if r in PRO_PATIENT)
        cntu = Counter(r for l in u.reasons_all for r in set(l) if r in PRO_PLAN)
        gl = Counter(x.upper() for l in o.guideline_bodies for x in set(l))
        play[a] = {"n_overturned": int(len(o)), "n_upheld": int(len(u)),
                   "overturn_rate": round(float(g.overturned.mean()), 3),
                   "winning_reasons": [(r, round(c / len(o), 3)) for r, c in cnt.most_common(5)],
                   "losing_reasons": [(r, round(c / max(len(u), 1), 3)) for r, c in cntu.most_common(4)],
                   "guidelines_cited_in_wins": [g_ for g_, _ in gl.most_common(6)],
                   "fda_on_label_in_wins": round(float(o.fda_on_label.mean()), 3),
                   "failed_prior_in_wins": round(float(o.failed_prior.mean()), 3),
                   "top_treatments": list(o.treatment_n.value_counts().head(6).index)}
    # delay
    d = df[df.DaysToReview.notna()].copy()
    d["group"] = np.where(d.cc_any, "clear-cut overturn", np.where(d.overturned, "other overturn", "upheld"))
    delay = {}
    for grp, g in d.groupby("group"):
        delay[grp] = {"n": int(len(g)), "median": float(g.DaysToReview.median()),
                      "iqr": [float(g.DaysToReview.quantile(.25)), float(g.DaysToReview.quantile(.75))],
                      "mean": round(float(g.DaysToReview.mean()), 2),
                      "median_days_to_adopt": float(g.DaysToAdopt.median())}
    cc, oth = d[d.group == "clear-cut overturn"], d[d.group == "other overturn"]
    delay["cc_minus_other_median"] = boot_median_diff(cc.DaysToReview, oth.DaysToReview)
    delay["mannwhitney_p"] = float(stats.mannwhitneyu(cc.DaysToReview, oth.DaysToReview).pvalue)
    by = {}
    for t, g in d.groupby("IMRType"):
        c_, o_ = g[g.group == "clear-cut overturn"].DaysToReview, g[g.group == "other overturn"].DaysToReview
        by[t] = {"cc_median": float(c_.median()), "other_median": float(o_.median()), "n_cc": int(len(c_)),
                 "diff": boot_median_diff(c_, o_), "cc_over_30_days": rate(c_ > 30)}
    delay["by_imr_type"] = by
    delay["cc_total_patient_days"] = int(cc.DaysToReview.sum())
    delay["cc_by_year_median"] = {int(y): float(g.DaysToReview.median()) for y, g in cc.groupby("ReportYear") if len(g) >= 20}
    return {"associations_mh": assoc, "playbook": play, "delay": delay}


# --------------------------------------------------------------------------- figures
def figures(df, r2, r3):
    FIG.mkdir(parents=True, exist_ok=True)
    yrs = [y for y in r2["by_year"] if y["n"] >= 100]   # 2001 has 28 rows
    x = [y["year"] for y in yrs]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for key, col, lab in [("overturn", GREY, "Overturned (all decisions)"),
                          ("cc_any", BLUE, "Clear-cut wrongful denial (any criterion)"),
                          ("cc_strict", ORANGE, "Clear-cut: FDA label or named guideline")]:
        p = [y[key]["rate"] for y in yrs]; lo = [y[key]["lo"] for y in yrs]; hi = [y[key]["hi"] for y in yrs]
        ax.plot(x, p, "-o", color=col, lw=2, ms=3.5, label=lab)
        ax.fill_between(x, lo, hi, color=col, alpha=.15, lw=0)
    ax.axvspan(2001.5, 2006.5, color="#efeee9", zorder=0); ax.axvspan(2006.5, 2015.5, color="#f5f4f0", zorder=0)
    ax.text(2004, .97, "short\nsummaries", ha="center", va="top", fontsize=7, color=INK2)
    ax.text(2011, .97, "reasoning only,\nno plan rationale", ha="center", va="top", fontsize=7, color=INK2)
    ax.set_ylim(0, 1); ax.set_xlim(2001.5, 2025.5)
    ax.set_ylabel("Share of IMR decisions (95% CI)")
    ax.set_title("Clear-cut wrongful denials among California IMR decisions, 2001-2025", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(0, .62))
    fig.tight_layout(); fig.savefig(FIG / "atlas_trend.png"); plt.close(fig)

    ar = [a for a in r2["areas"] if a["area"] in FOCUS]
    ar.sort(key=lambda a: a["cc_any"]["rate"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    yy = np.arange(len(ar))
    for off, key, col, lab in [(-.2, "overturn", GREY, "Overturned"), (.2, "cc_any", BLUE, "Clear-cut wrongful denial")]:
        v = [a[key]["rate"] for a in ar]
        err = [[a[key]["rate"] - a[key]["lo"] for a in ar], [a[key]["hi"] - a[key]["rate"] for a in ar]]
        ax.barh(yy + off, v, .38, color=col, label=lab, xerr=err, error_kw={"lw": .8, "ecolor": INK2})
    ax.set_yticks(yy, [f"{a['label']} (n={a['n']:,})" for a in ar], fontsize=7.5)
    ax.set_xlim(0, 1); ax.set_xlabel("Share of decisions in area (95% CI)")
    ax.set_title("Overturn and clear-cut wrongful-denial rates by area, 2001-2026", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "atlas_areas.png"); plt.close(fig)

    d = df[df.DaysToReview.notna()].copy()
    d["group"] = np.where(d.cc_any, "clear-cut overturn", np.where(d.overturned, "other overturn", "upheld"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, t in zip(axes, ["Standard", "Expedited"]):
        g = d[d.IMRType == t]
        for grp, col in [("clear-cut overturn", BLUE), ("other overturn", AQUA), ("upheld", GREY)]:
            v = np.sort(g[g.group == grp].DaysToReview.values)
            if len(v):
                ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=col, lw=2,
                        label=f"{grp} (median {np.median(v):.0f} d, n={len(v):,})")
        ax.set_xlim(0, 60 if t == "Standard" else 20); ax.set_title(f"{t} IMR", fontsize=9, loc="left")
        ax.set_xlabel("Days to review"); ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    axes[0].set_ylabel("Cumulative share of cases")
    fig.suptitle("Time to IMR decision: clear-cut wrongful denials wait as long as other cases", fontsize=10, x=.02, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "atlas_delay.png"); plt.close(fig)

    # winning-reason heatmap for focus areas (sequential, one hue)
    reasons = sorted(PRO_PATIENT)
    pb = r3["playbook"]
    rows = [a for a in FOCUS if a in pb]
    rp = df[df.reasoning_present & df.overturned]
    M = np.array([[rp[rp.area == a].reasons_all.map(lambda l: r in l).mean() for r in reasons] for a in rows])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(reasons)), [r.replace("_", " ") for r in reasons], rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)), [LABEL.get(a, a) for a in rows], fontsize=7.5); ax.grid(False)
    for i in range(len(rows)):
        for j in range(len(reasons)):
            ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=6, color="white" if M[i, j] > .55 else INK)
    ax.set_title("What reviewers cite when they overturn, by treatment area", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, fraction=.03, label="share of overturns citing reason")
    fig.tight_layout(); fig.savefig(FIG / "atlas_reasons.png"); plt.close(fig)


def main():
    df = load()
    val, sens, spec = validation(df)
    r1, r2, r3 = rq1(df), rq2(df), rq3(df)
    # misclassification-corrected overall clear-cut share among overturns (Rogan-Gladen)
    obs = r2["overall"]["cc_any_of_overturns"]["rate"]
    if sens + spec > 1:
        r2["overall"]["cc_any_of_overturns_corrected"] = round(float(np.clip((obs + spec - 1) / (sens + spec - 1), 0, 1)), 4)
    cost = {}
    log = ROOT / "logs" / "atlas.jsonl"
    if log.exists():
        for l in log.open():
            r = json.loads(l)
            k = r["step"] + "|" + r["model"]
            c = cost.setdefault(k, {"calls": 0, "usd": 0.0, "in": 0, "out": 0})
            c["calls"] += 1; c["usd"] += r.get("usd", 0); c["in"] += r["in"]; c["out"] += r["out"]
        for c in cost.values():
            c["usd"] = round(c["usd"], 3)
    res = {"taxonomy_version": TAXONOMY_VERSION, "extractor": df.extractor.mode().iat[0], "n_rows": int(len(df)),
           "framing": "descriptive: Findings are written after the decision, so the atlas describes reviewer reasoning; it is not a predictor",
           "validation": val, "rq1": r1, "rq2": r2, "rq3": r3, "cost": cost}
    (ROOT / "results" / "atlas.json").write_text(json.dumps(res, indent=1, default=str))
    (A / "playbook.json").write_text(json.dumps(r3["playbook"], indent=1))
    figures(df, r2, r3)
    # compact page summary
    hv = val["hand_vs_extractor"]
    page = {"title": "Wrongful-Denial Atlas", "source": "California DMHC IMR determinations (CHHS Open Data), 2001-2026",
            "n_decisions": int(len(df)), "taxonomy_version": TAXONOMY_VERSION, "extractor": res["extractor"],
            "headline": {k: r2["overall"][k] for k in ("overturn_rate", "cc_any_of_overturns", "cc_strict_of_overturns", "cc_any_of_all")},
            "trend": [{"year": y["year"], "n": y["n"], "overturn": y["overturn"]["rate"], "cc_any": y["cc_any"]["rate"],
                       "cc_any_lo": y["cc_any"]["lo"], "cc_any_hi": y["cc_any"]["hi"], "cc_strict": y["cc_strict"]["rate"]}
                      for y in r2["by_year"]],
            "trend_test_2016_2025": r2["trend"]["cc_any_2016_2025"],
            "areas": [{"area": a["area"], "label": a["label"], "n": a["n"], "overturn": a["overturn"]["rate"],
                       "cc_any": a["cc_any"]["rate"], "cc_any_lo": a["cc_any"]["lo"], "cc_any_hi": a["cc_any"]["hi"],
                       "top_treatments": list(a["top_treatments"])[:3]} for a in r2["areas"] if a["area"] in FOCUS],
            "delay_days_to_review": {k: v for k, v in r3["delay"].items() if k in ("clear-cut overturn", "other overturn", "upheld")},
            "playbook": {a: {"winning_reasons": p["winning_reasons"][:3], "guidelines": p["guidelines_cited_in_wins"][:4]}
                         for a, p in r3["playbook"].items() if a in FOCUS},
            "validation": {"hand_n": hv["area"]["n"], **{f"kappa_{f}": hv[f]["kappa"] for f in ("area", "plan_rationale", "decisive_reason", "cc_any")},
                           **({f"gemini_kappa_{f}": val["gemini_vs_extractor"][f]["kappa"] for f in ("area", "decisive_reason", "cc_any")}
                              if "gemini_vs_extractor" in val else {})},
            "figures": ["results/figures/atlas_trend.png", "results/figures/atlas_areas.png",
                        "results/figures/atlas_delay.png", "results/figures/atlas_reasons.png"],
            "caveats": ["Only appealed denials that reached IMR (selection)", "No insurer name in the data",
                        "LLM extraction errors (see validation)", "Findings are written after the decision: descriptive, not predictive"]}
    (ROOT / "docs" / "data" / "atlas.json").write_text(json.dumps(page, indent=1, default=str))
    print(json.dumps({"overall": r2["overall"], "trend": r2["trend"],
                      "hand": {f: hv[f]["kappa"] for f in FIELDS}, "cc_vs_hand": val["cc_any_vs_hand"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
