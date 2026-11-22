"""Offline replay of the real Streamlit app (app.py) for the demo video.

Run from the repo root:  streamlit run docs/build/demo/replay_app.py
app.py runs unchanged; only appealio.agent.run is replaced by a function that walks the real graph's node names
and returns a STORED run of the production agent on benchmark case MN24-41053. The OpenAI key is forced to a dummy
value so no paid API call can succeed."""
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENAI_API_KEY"] = "offline-replay-no-api-calls"
os.environ.setdefault("OPENROUTER_API_KEY", "")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
log = HERE / "replay_calls.jsonl"
log.write_text("")
os.environ["APPEALIO_LOG"] = str(log)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import streamlit as st  # noqa: E402

from appealio import agent  # noqa: E402

STATE = json.load(open(HERE / "replay_state.json"))
STAGES = [("scrub", "PHI scrubbed on device"), ("intake", "typed case file extracted"),
          ("triage", "calibrated chance from similar IMR decisions"), ("research", "PubMed + past-case tools → evidence registry"),
          ("draft", "draft 1 (gpt-5-mini)"), ("critic", "gpt-5 critic + citation-ID check: revise"),
          ("draft", "draft 2"), ("critic", "critic approves"), ("finalize", "letter + chance + disclaimer")]


def replay(text, image_data_url=None, case_file=None):
    for node, what in STAGES:
        st.toast(f"**{node}** · {what}")
        time.sleep(0.9)
    return dict(STATE)


agent.run = replay
exec(compile((ROOT / "app.py").read_text(), str(ROOT / "app.py"), "exec"), {"__name__": "__main__"})
st.sidebar.markdown("### Replay mode\nOffline demo: the agent's outputs are a **stored run** of the production "
                    "agent (v2) on de-identified benchmark case MN24-41053. No API calls are made, so the time and "
                    "cost shown are for the replay; similarity scores were not stored.")
