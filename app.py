"""Appealio Streamlit front end.  Run: streamlit run app.py"""
import base64
import io
import json
import time

import streamlit as st

from appealio import agent, llm, triage

st.set_page_config(page_title="Appealio", page_icon="⚖️", layout="wide")
st.title("Appealio")
st.caption("Turn a health-insurance denial into a cited appeal for California Independent Medical Review.")

with st.expander("How this works, and its limits"):
    st.markdown("""
1. **Privacy first:** names, IDs, dates, addresses, phones and emails are removed *on your device* before any AI call.
2. **Chance of winning:** a decision model compares your case with 36,758 past California IMR decisions (2001–2023).
3. **Research:** an agent searches PubMed and past decisions for evidence.
4. **Draft and check:** a letter is drafted, then a second AI reviewer checks that every citation is real and every fact is in your case. It revises up to twice.

**Limits:** the estimate is statistical, not a guarantee, and not legal or medical advice. Results were
validated on California IMR data only. Always have your doctor review the letter. See `MODEL_CARD.md`.
""")

left, right = st.columns([1, 1])
with left:
    up = st.file_uploader("Upload denial letter (.txt, .pdf, or photo)", type=["txt", "pdf", "png", "jpg", "jpeg"])
    text = st.text_area("…or paste the denial letter", height=260,
                        value=open("examples/denial_dupixent.txt").read() if not up else "")
    image_url, consent = None, True
    if up is not None:
        data = up.read()
        if up.type == "application/pdf":
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
        elif up.type.startswith("image/"):
            image_url = f"data:{up.type};base64,{base64.b64encode(data).decode()}"
            consent = st.checkbox("I understand a photo cannot be scrubbed locally and will be sent to OpenAI "
                                  "with any personal details visible in it. (Cover them first if you prefer.)")
        else:
            text = data.decode("utf-8", "ignore")
    go = st.button("Build my appeal", type="primary", disabled=not consent or not (text.strip() or image_url))

if go:
    t0 = time.time()
    n0 = sum(1 for _ in open(llm._LOG)) if llm._LOG.exists() else 0
    with st.spinner("Scrubbing, estimating, researching, drafting, checking… (1–3 min)"):
        s = agent.run(text, image_data_url=image_url)
    calls = [json.loads(l) for l in open(llm._LOG)][n0:]
    with right:
        p = s["p_overturn"]
        st.metric("Estimated chance the denial is overturned", f"{p:.0%}")
        st.progress(p)
        if triage.worth_appealing(p):
            st.success("Worth appealing: cases like this are often overturned.")
        else:
            st.warning("A harder case on paper, but many such appeals still win. Adding the missing records "
                       "and a doctor's letter of medical necessity matters most. The letter below is ready either way.")
        st.caption(f"Decision model: {s['triage_model']} · similar past cases overturned: {s['p_knn']:.0%} · "
                   f"drafted with {'strong' if s['route'] == 'strong' else 'cheap'} model · "
                   f"{s['revisions']} critic round(s) · {time.time() - t0:.0f}s · ${sum(c['usd'] for c in calls):.3f}")
        if s["intake"].get("injection_detected"):
            st.warning("The letter contained instructions aimed at AI systems. They were ignored: "
                       f"“{s['intake']['injection_text'][:200]}”")
        if s["phi_removed"]:
            st.info("Removed before any AI call: " + ", ".join(f"{v}× {k}" for k, v in s["phi_removed"].items()))
    st.subheader("Your appeal letter")
    letter = f"{s['letter']['subject']}\n\n{s['letter']['body']}"
    st.text_area("Edit before sending", letter, height=500)
    st.download_button("Download letter", letter, file_name="appeal_letter.txt")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Evidence")
        for k, v in s["evidence"].items():
            if k.startswith("PMID:"):
                pm = k.split(":")[1]
                st.markdown(f"- [{k}](https://pubmed.ncbi.nlm.nih.gov/{pm}/) {v['title']} *{v['journal']}* {v['year']}")
            else:
                st.markdown(f"- **{k}** ({v['outcome']}) {v['treatment']}")
    with c2:
        st.subheader("Reviewer check")
        st.json({"approved": s["critique"]["approved"], **s["citation_check"],
                 "unsupported_claims": s["critique"]["unsupported_claims"],
                 "fabricated_facts": s["critique"]["fabricated_facts"]})
        st.subheader("Most similar past decisions")
        st.dataframe([{"case": h["id"], "year": h["year"], "treatment": h["treatment_sub"],
                       "outcome": "overturned" if h["overturned"] else "upheld", "similarity": round(h["sim"], 3)}
                      for h in s["hits"][:8]])
    st.caption("Appealio is a research prototype. Not legal or medical advice.")
