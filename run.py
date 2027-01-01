#!/usr/bin/env python3
"""Entry point: python LoWSP/run.py <stage>."""
from __future__ import annotations

import sys
from pathlib import Path

RELEASE = Path(__file__).resolve().parent
REPO = RELEASE.parent
sys.path.insert(0, str(RELEASE))
sys.path.insert(0, str(REPO))

from lowsp.cli import main

if __name__ == "__main__":
    main()
