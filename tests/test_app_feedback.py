"""Streamlit app contest form (app.py): runs the app with the agent mocked and checks that a submitted
contest lands in the feedback JSONL, scrubbed, with the estimate attached."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FAKE = {"p_overturn": 0.42, "p_raw": 0.3, "p_knn": 0.5, "triage_model": "gpt-4.1-mini", "route": "cheap",
        "revisions": 1, "intake": {"injection_detected": False}, "phi_removed": {}, "case_file": "Requested: X",
        "letter": {"subject": "Appeal", "body": "Body"}, "evidence": {}, "hits": [],
        "critique": {"approved": True, "unsupported_claims": [], "fabricated_facts": []},
        "citation_check": {"cited": [], "not_in_evidence": [], "n_cited": 0}}


def test_contest_form_logs(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from appealio import agent, llm
    monkeypatch.setattr(agent, "run", lambda *a, **k: FAKE)
    monkeypatch.setattr(llm, "_LOG", tmp_path / "calls.jsonl")
    (tmp_path / "calls.jsonl").touch()  # the mocked agent makes no calls, so nothing would create it
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.button[0].click().run()
    assert at.metric[0].value == "42%"
    # app.py re-executes on every run and builds FEEDBACK from llm.ROOT: point it at tmp_path
    monkeypatch.setattr(llm, "ROOT", tmp_path)
    at.multiselect[0].set_value(["The chance estimate is wrong"])
    at.radio[0].set_value("Upheld (I lost)")
    at.text_area[-1].input("My doctor Dr. Jane Roe disagrees; call 415-555-0199.")
    at.button[-1].click().run()
    assert not at.exception
    rows = [json.loads(l) for l in (tmp_path / "logs" / "feedback.jsonl").open()]
    assert rows[-1]["reported_outcome"] == "upheld" and rows[-1]["p_overturn"] == 0.42
    assert "555-0199" not in rows[-1]["comment"] and "Roe" not in rows[-1]["comment"]
    assert at.success  # thank-you message shown
