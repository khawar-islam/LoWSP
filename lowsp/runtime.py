"""Path and configuration helpers for the LoWSP release."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

RELEASE = Path(__file__).resolve().parents[1]
REPO = RELEASE
PROTOCOL = RELEASE / "protocol"
TEMPLATES = RELEASE / "templates"


def config_path() -> Path:
    env = os.environ.get("LOWSP_CONFIG")
    if env:
        return Path(env).expanduser().resolve()
    local = RELEASE / "config.yaml"
    if local.exists():
        return local
    return RELEASE / "config.example.yaml"


def load_config() -> dict:
    path = config_path()
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    cfg = yaml.safe_load(path.read_text()) or {}
    cfg["_config_path"] = str(path)
    return cfg


def work_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    raw = cfg.get("work_dir") or "work"
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (RELEASE / path).resolve()
    return path


def activate() -> dict:
    """Put the repository on sys.path and point LMUData at the configured dataset root."""
    cfg = load_config()
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    if str(RELEASE) not in sys.path:
        sys.path.insert(0, str(RELEASE))
    lmu = Path(cfg["lmu_data"]).expanduser()
    if not lmu.is_absolute():
        lmu = (RELEASE / lmu).resolve()
    else:
        lmu = lmu.resolve()
    os.environ["LMUData"] = str(lmu)
    _install_api_key(cfg)
    os.environ.setdefault("LOWSP_SHARDS", str(int(cfg.get("shards", 1))))
    work = work_dir(cfg)
    work.mkdir(parents=True, exist_ok=True)
    return cfg


CFG = None
WORK = None


def _install_api_key(cfg: dict) -> None:
    """Load the programmer key from the environment or a local file. The key is never printed."""
    import re

    def load_key() -> str:
        env = os.environ.get("OPENAI_API_KEY", "").strip()
        if env:
            return env
        raw = Path(cfg.get("api_key_file") or "llm_key.txt").expanduser()
        path = raw if raw.is_absolute() else (RELEASE / raw)
        if not path.exists():
            raise FileNotFoundError(
                "Programmer API key not found. Set OPENAI_API_KEY or create LoWSP/llm_key.txt"
            )
        text = path.read_text()
        quoted = re.search(r'"([^"]+)"', text)
        if quoted:
            return quoted.group(1)
        bare = re.search(r"=\s*(\S+)", text)
        if bare:
            return bare.group(1).strip().strip('"')
        raise RuntimeError('llm_key.txt: expected  gpt = "<key>"')

    def redact(text: str) -> str:
        try:
            key = load_key()
        except Exception:
            return text
        return text.replace(key, "<REDACTED_KEY>")

    try:
        from hallu_probe.wsp.astra import apikey
    except Exception:
        return
    apikey.load_key = load_key
    apikey.redact = redact


def bind():
    global CFG, WORK
    CFG = activate()
    WORK = work_dir(CFG)
    return CFG, WORK
