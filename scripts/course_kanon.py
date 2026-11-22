"""Course gap 4b.17 (Lecture 4b, k-anonymity): how re-identifiable are the released benchmark and atlas rows by
their quasi-identifiers, and what does generalisation + suppression to k >= 5 cost in utility?

Releases measured:
  atlas      data/atlas/atlas.parquet, 42,749 DMHC IMR decisions 2001-26 (one row per decision)
  benchmark  data/benchmark/imr_appeal.jsonl, 265 IMR-Appeal cases (2024-25 dev/test)
Quasi-identifier (QI) sets, from weakest to strongest attacker knowledge:
  Q1 base demographics   year, age band, gender
  Q2 + clinical category  Q1 + diagnosis category + treatment category + review type (MN/EI/UC)
  Q3 + subcategory        Q2 + diagnosis subcategory + treatment subcategory  (all DMHC-published columns)
  Q4 + atlas free text    Q2 + the LLM-extracted `treatment` string (only the atlas adds this column)
For each: smallest k, share of rows in equivalence classes of size < 5 (and k = 1, unique rows).
Then a generalisation lattice (year -> 5-yr band -> era -> *, age -> 3 bands -> *, subcategory -> category ->
*, treatment string -> first word -> *) is searched for the least-generalised node that reaches k >= 5 with
<= 5% of rows suppressed; utility loss is reported as (a) suppressed rows, (b) the discernibility metric,
(c) AUC of a metadata logistic regression predicting `overturned` from the QIs (temporal split: train <= 2023,
test 2024-25) before vs after anonymisation, and (d) max abs error of per-(diagnosis category) overturn rates.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "course_kanon.json"
K = 5


def kstats(df, qi):
    g = df.groupby(qi, dropna=False, observed=True)[qi[0]].transform("size")
    return {"qi": qi, "n": int(len(df)), "min_k": int(g.min()), "n_classes": int(df.groupby(qi, dropna=False).ngroups),
            "frac_k_lt5": round(float((g < K).mean()), 4), "frac_unique": round(float((g == 1).mean()), 4),
            "median_k": float(g.median())}


def gen_year(y, lvl):
    if lvl == 0: return y.astype(str)
    if lvl == 1: return (y // 5 * 5).astype(str) + "-" + (y // 5 * 5 + 4).astype(str)
    if lvl == 2: return np.where(y <= 2012, "2001-12", "2013-26")
    return pd.Series("*", index=y.index)


AGE3 = {"0 to 10": "0-20", "11 to 20": "0-20", "21 to 30": "21-50", "31 to 40": "21-50", "41 to 50": "21-50",
        "51 to 64": "51+", "65+": "51+"}


def gen_age(a, lvl):
    if lvl == 0: return a
    if lvl == 1: return a.map(lambda x: AGE3.get(x, "unk"))
    return pd.Series("*", index=a.index)


def gen_sub(sub, cat, lvl):
    if lvl == 0: return sub
    if lvl == 1: return cat
    return pd.Series("*", index=sub.index)


def gen_txt(t, lvl):
    if lvl == 0: return t.fillna("").str.lower().str.strip()
    if lvl == 1: return t.fillna("").str.lower().str.extract(r"^([a-z0-9\-]+)")[0].fillna("")
    return pd.Series("*", index=t.index)


def meta_auc(df, cols):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import OneHotEncoder
    tr = df[df.year_raw <= 2023]; te = df[df.year_raw.isin([2024, 2025])]
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
    X = enc.fit_transform(tr[cols].astype(str)); Xt = enc.transform(te[cols].astype(str))
    m = LogisticRegression(max_iter=2000, C=1.0).fit(X, tr.overturned.astype(int))
    return round(float(roc_auc_score(te.overturned.astype(int), m.predict_proba(Xt)[:, 1])), 4), len(te)


def lattice(A, qi_kind):
    """All lattice nodes reaching k >= 5 with <= 5% suppression. qi_kind: 'Q3' (DMHC columns) or 'Q4' (atlas text)."""
    feas = []
    for ly, la, ld, lt in itertools.product(range(4), range(3), range(3), range(3)):
        G = pd.DataFrame({"year": gen_year(A.year_raw, ly), "age": gen_age(A.AgeRange, la),
                          "gender": A.PatientGender, "type": A.Type,
                          "dx": gen_sub(A.DiagnosisSubCategory, A.DiagnosisCategory, ld),
                          "txc": A.TreatmentCategory if lt < 2 else pd.Series("*", index=A.index)})
        if qi_kind == "Q3":
            G["tx"] = gen_sub(A.TreatmentSubCategory, A.TreatmentCategory, lt)
        else:
            G["tx"] = gen_txt(A.treatment, lt)
            G["dx"] = A.DiagnosisCategory if ld < 2 else pd.Series("*", index=A.index)
            if ld == 1:
                continue  # dx level 1 == level 0 for Q4 (category only)
        qi = list(G.columns)
        size = G.groupby(qi, observed=True)[qi[0]].transform("size")
        supp = float((size < K).mean())
        if supp > 0.05:
            continue
        kept = size >= K
        # discernibility metric (Bayardo-Agrawal): sum of squared class sizes + n per suppressed row; per row
        dm = float(((size[kept].astype(float)).sum() + len(A) * (~kept).sum()) / len(A))
        feas.append({"levels": dict(zip(["year", "age", "dx", "tx"], (ly, la, ld, lt))),
                     "suppressed_frac": round(supp, 4), "discernibility_per_row": round(dm, 1), "_G": G, "_kept": kept})
    return feas


def node_auc(A, G, kept):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import OneHotEncoder
    gcols = list(G.columns)
    full = pd.concat([G, A[["overturned", "year_raw"]]], axis=1)
    tr = full[(full.year_raw <= 2023) & kept.values]; te = full[full.year_raw.isin([2024, 2025])]
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
    m = LogisticRegression(max_iter=2000).fit(enc.fit_transform(tr[gcols].astype(str)), tr.overturned.astype(int))
    p = m.predict_proba(enc.transform(te[gcols].astype(str)))[:, 1]
    p = np.where(kept.values[te.index], p, tr.overturned.mean())  # suppressed test rows get the base rate
    return round(float(roc_auc_score(te.overturned.astype(int), p)), 4)


def main():
    out = {"k_target": K}
    A = pd.read_parquet(ROOT / "data/atlas/atlas.parquet")
    A["year_raw"] = A.ReportYear
    A["tx_text"] = A.treatment.fillna("").str.lower().str.strip()
    q1 = ["ReportYear", "AgeRange", "PatientGender"]
    q2 = q1 + ["DiagnosisCategory", "TreatmentCategory", "Type"]
    q3 = q2 + ["DiagnosisSubCategory", "TreatmentSubCategory"]
    q4 = q2 + ["tx_text"]
    out["atlas_before"] = {name: kstats(A, q) for name, q in [("Q1", q1), ("Q2", q2), ("Q3", q3), ("Q4", q4)]}

    B = pd.DataFrame([json.loads(l) for l in open(ROOT / "data/benchmark/imr_appeal.jsonl")])
    bq = ["year", "age", "gender", "diagnosis", "treatment", "type"]
    out["benchmark_before"] = {"Q1": kstats(B, ["year", "age", "gender"]), "Q2": kstats(B, bq)}
    # the benchmark is a subset of the public DMHC table, so an attacker can also count matches in the full table
    Afull = A.rename(columns={"ReportYear": "year", "AgeRange": "age", "PatientGender": "gender",
                              "DiagnosisCategory": "diagnosis", "TreatmentCategory": "treatment_cat", "Type": "type"})
    cnt = Afull.groupby(["year", "age", "gender", "diagnosis", "treatment_cat", "type"]).size()
    keyed = B.rename(columns={"treatment": "treatment_cat"}).set_index(
        ["year", "age", "gender", "diagnosis", "treatment_cat", "type"]).index
    kfull = np.array([cnt.get(t, 0) for t in keyed])
    out["benchmark_k_in_full_public_table_Q2"] = {"min_k": int(kfull.min()), "frac_k_lt5": round(float((kfull < K).mean()), 4),
                                                  "median_k": float(np.median(kfull))}

    # utility baseline
    base_cols = ["ReportYear", "AgeRange", "PatientGender", "DiagnosisCategory", "TreatmentCategory", "Type",
                 "DiagnosisSubCategory", "TreatmentSubCategory"]
    auc0, nte = meta_auc(A, base_cols)
    rate0 = A.groupby("DiagnosisCategory").overturned.mean()
    out["utility_before"] = {"meta_lr_auc_2024_25": auc0, "n_test": nte}
    for kind in ["Q3", "Q4"]:
        feas = lattice(A, kind)
        for f in feas:
            f["meta_lr_auc_2024_25"] = node_auc(A, f["_G"], f["_kept"])
        pick = {"min_discernibility": min(feas, key=lambda f: f["discernibility_per_row"]),
                "max_auc": max(feas, key=lambda f: f["meta_lr_auc_2024_25"])}
        res = {"n_feasible_nodes": len(feas)}
        for why, f in pick.items():
            G, kept = f["_G"], f["_kept"]
            AG = pd.concat([G.add_prefix("g_"), A[["overturned", "DiagnosisCategory"]]], axis=1)[kept.values]
            post = kstats(AG, [c for c in AG.columns if c.startswith("g_")])
            rate1 = AG.groupby("DiagnosisCategory").overturned.mean()
            big = rate0.index[A.DiagnosisCategory.value_counts().reindex(rate0.index) >= 100]
            diff = (rate1.reindex(big) - rate0.reindex(big)).abs()
            res[why] = {k: v for k, v in f.items() if not k.startswith("_")}
            res[why].update({"after": {k: post[k] for k in ["min_k", "n_classes", "frac_k_lt5", "median_k"]},
                             "auc_change": round(f["meta_lr_auc_2024_25"] - auc0, 4),
                             "max_abs_err_overturn_rate_by_dx_cat_n>=100": round(float(diff.max()), 4)})
        res["all_nodes"] = [{k: v for k, v in f.items() if not k.startswith("_")} for f in feas]
        out[f"anonymised_{kind}"] = res
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
