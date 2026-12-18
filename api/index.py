"""Vercel Python Serverless Function entrypoint for PhishTrap ML API."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api_server import load_artifacts, make_handler  # noqa: E402

_MODEL, _METRICS = load_artifacts()
_ALLOWED_ORIGIN = os.environ.get("ALLOWED_ORIGINS", "*")

handler = make_handler(_MODEL, _METRICS, _ALLOWED_ORIGIN)
