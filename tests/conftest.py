from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

_TMP = tempfile.mkdtemp(prefix="insightforge_test_")
os.environ["INSIGHTFORGE_DATA_DIR"] = _TMP
os.environ["INSIGHTFORGE_DEMO_MODE"] = "true"
for k in ("LLM_API_KEY", "LLM2_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_BASE_URL"):
    os.environ.pop(k, None)

from core.config import get_settings  # noqa: E402

get_settings.cache_clear()

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"


@pytest.fixture
def db(tmp_path):
    from database.db import Database

    return Database(tmp_path / "t.sqlite3")


@pytest.fixture
def svc(db):
    from core.service import ProjectService

    return ProjectService(db=db)
