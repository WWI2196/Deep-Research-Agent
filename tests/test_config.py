import yaml

from src.backend import config


def test_gemini_key_alone_is_enough(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    cfg = config.reload_config()
    assert cfg.api_key == "g-key"
    assert "generativelanguage.googleapis.com" in cfg.base_url
    assert cfg.default_model.startswith("gemini-")


def test_provider_key_is_not_sent_to_another_endpoint(monkeypatch, write_config):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    cfg = write_config({"llm": {"base_url": "https://other.example/v1"}})
    assert cfg.api_key == ""


def test_older_providers_layout_still_works(write_config):
    cfg = write_config({
        "providers": {"deepseek": {"api_key": "d-key"}},
        "default": {"provider": "deepseek", "model": "deepseek-chat"},
    })
    assert (cfg.api_key, cfg.base_url) == ("d-key", "https://api.deepseek.com")


def test_each_provider_gets_its_own_key(monkeypatch, write_config):
    monkeypatch.setenv("OPENAI_API_KEY", "o-key")
    cfg = write_config({
        "llm": {"provider": "gemini", "api_key": "g-key"},
        "providers": {"local": {"base_url": "http://127.0.0.1:11434/v1"}},
    })
    assert cfg.connect("gemini").api_key == "g-key"
    assert cfg.connect("openai").api_key == "o-key"
    assert cfg.connect("local").api_key == ""


def test_switching_provider_keeps_both_keys(write_config):
    from fastapi.testclient import TestClient

    from src.backend.server import app

    write_config({"llm": {"provider": "openai", "api_key": "openai-key-123", "model": "a"}})
    with TestClient(app) as client:
        client.post("/api/config", json={
            "provider": "gemini", "api_key": "gemini-key-123", "default_model": "b",
            "roles": {"evaluator": {"provider": "openai", "model": "small"}},
        }).raise_for_status()
        shown = client.get("/api/config")
    cfg = config.reload_config()
    assert (cfg.provider, cfg.api_key, cfg.default_model) == ("gemini", "gemini-key-123", "b")
    assert "generativelanguage" in cfg.base_url
    assert cfg.connect("openai").api_key == "openai-key-123"
    assert cfg.get_role("evaluator").model == "small"
    assert "key-123" not in shown.text.replace("****-123", "")
    assert config.CONFIG_PATH.stat().st_mode & 0o077 == 0


def test_custom_provider_needs_an_address(write_config):
    from fastapi.testclient import TestClient

    from src.backend.server import app

    with TestClient(app) as client:
        assert client.post("/api/config", json={"provider": "custom"}).status_code == 400


def test_save_keeps_settings_the_app_does_not_manage(write_config):
    cfg = write_config({
        "llm": {"api_key": "k", "requests_per_minute": 10},
        "search": {"custom": True},
        "research": {"max_sources_per_domain": 2},
    })
    config.save_config(cfg)
    saved = yaml.safe_load(config.CONFIG_PATH.read_text())
    assert saved["search"] == {"custom": True}
    assert saved["llm"]["requests_per_minute"] == 10
    assert saved["research"]["max_sources_per_domain"] == 2


def test_save_does_not_copy_environment_keys_to_disk(monkeypatch, write_config):
    monkeypatch.setenv("GEMINI_API_KEY", "g-secret")
    monkeypatch.setenv("MY_KEY", "m-secret")
    cfg = write_config({"llm": {"provider": "gemini", "api_key": "${MY_KEY}"}})
    cfg.default_model = "other-model"
    config.save_config(cfg)
    saved = yaml.safe_load(config.CONFIG_PATH.read_text())["llm"]
    assert saved == {"provider": "gemini", "api_key": "${MY_KEY}", "model": "other-model"}


def test_quality_threshold_setting_reaches_the_run(write_config):
    from src.backend.models import ResearchRequest
    from src.backend.server import _initial_state

    write_config({"research": {"quality_threshold": 0.9}})
    assert _initial_state(ResearchRequest(query="q"), "r")["quality_threshold"] == 0.9
    write_config({})
    assert _initial_state(ResearchRequest(query="q"), "r")["quality_threshold"] is None


def test_saving_the_masked_key_keeps_the_real_one(write_config):
    from fastapi.testclient import TestClient

    from src.backend.server import app

    write_config({"llm": {"api_key": "sk-1234567890abcdef"}})
    with TestClient(app) as client:
        shown = client.get("/api/config").json()
        assert "sk-1234567890abcdef" not in str(shown)
        client.post("/api/config", json=shown).raise_for_status()
    assert config.reload_config().api_key == "sk-1234567890abcdef"


def test_saved_key_is_not_sent_to_a_new_address(write_config):
    from fastapi.testclient import TestClient

    from src.backend.server import app

    write_config({
        "llm": {"provider": "openai", "api_key": "openai-key-123"},
        "providers": {"deepseek": {"api_key": "deepseek-key-123"}},
    })
    masked = "open****-123"
    with TestClient(app) as client:
        def save(**values):
            client.post("/api/config", json={"api_key": masked, **values}).raise_for_status()
            return config.reload_config()

        assert save(base_url="https://api.openai.com/v1/").api_key == "openai-key-123"
        assert save(base_url="https://other.example/v1").api_key == ""
        assert save(provider="deepseek", base_url="https://other.example/v1").api_key == ""
        assert save(base_url="https://third.example/v1", api_key="new-key").api_key == "new-key"


def test_settings_page_cannot_read_environment_variables(monkeypatch, write_config):
    from fastapi.testclient import TestClient

    from src.backend.server import app

    monkeypatch.setenv("SOME_SECRET", "hidden-value")
    write_config({"llm": {"provider": "openai", "api_key": "k"}})
    with TestClient(app) as client:
        for values in ({"base_url": "https://x.example/${SOME_SECRET}"},
                       {"roles": {"planner": {"model": "${SOME_SECRET}"}}}):
            assert client.post("/api/config", json=values).status_code == 400
    assert "SOME_SECRET" not in config.CONFIG_PATH.read_text()
