"""Point every path the app derives from $HOME at a throwaway directory before it is imported."""

import os
import tempfile

_HOME = tempfile.mkdtemp(prefix="deep-research-tests-")
os.environ["HOME"] = _HOME
os.environ["PYTHON_DOTENV_DISABLED"] = "1"  # keep a real key in .env out of the tests
for name in list(os.environ):
    if name.startswith("LLM_") or name.endswith(("_API_KEY", "_MODEL")):
        del os.environ[name]

import pytest  # noqa: E402

from src.backend import config, llm  # noqa: E402
from src.backend.persistence import init_db  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_app_state():
    """Each test starts with an empty config, database schema and LLM client."""
    config.CONFIG_PATH.unlink(missing_ok=True)
    config.reload_config()
    llm.invalidate_client_cache()
    init_db()


@pytest.fixture
def write_config():
    import yaml

    def _write(data: dict) -> config.AppConfig:
        config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        config.CONFIG_PATH.write_text(yaml.safe_dump(data), encoding="utf-8")
        return config.reload_config()

    return _write
