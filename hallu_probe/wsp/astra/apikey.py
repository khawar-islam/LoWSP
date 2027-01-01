"""Secure API-key loading. The key is read from llm_key.txt (format: gpt = "<key>") and is never printed/logged."""
import re
from pathlib import Path

KEY_FILE = Path(__file__).resolve().parents[3] / "llm_key.txt"


def load_key() -> str:
    m = re.search(r'"([^"]+)"', KEY_FILE.read_text())
    if not m:
        raise RuntimeError("llm_key.txt: expected  gpt = \"<key>\"")
    return m.group(1)


def redact(text: str) -> str:
    k = load_key()
    return text.replace(k, "<REDACTED_KEY>")
