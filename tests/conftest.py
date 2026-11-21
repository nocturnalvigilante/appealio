"""Shared test setup: never touch the real call log, never need a real API key."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy")  # llm.py builds a client at import; no call is made
