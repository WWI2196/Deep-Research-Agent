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
