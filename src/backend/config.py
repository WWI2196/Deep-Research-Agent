"""Configuration system.

Priority: environment variable > config.yaml > built-in default.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

CONFIG_DIR = Path.home() / ".deep-research"
CONFIG_PATH = CONFIG_DIR / "config.yaml"


@dataclass(frozen=True)
class ProviderPreset:
    """Connection defaults for a provider's OpenAI-compatible endpoint."""

    base_url: str
    key_env: tuple[str, ...]
    model: str
    max_output_tokens: int = 16000


# Checked in this order when a provider key is set but no provider is named.
PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "gemini": ProviderPreset(
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "gemini-3.8-flash", 60000,
    ),
    "openai": ProviderPreset("https://api.openai.com/v1", ("OPENAI_API_KEY",), "gpt-6.2-sol", 60000),
    "openrouter": ProviderPreset(
        "https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",), "anthropic/claude-sonnet-5.6",
        60000,
    ),
    "anthropic": ProviderPreset(
        "https://api.anthropic.com/v1/", ("ANTHROPIC_API_KEY",), "claude-sonnet-5-6", 32000,
    ),
    "deepseek": ProviderPreset(
        "https://api.deepseek.com", ("DEEPSEEK_API_KEY",), "deepseek-flash", 60000,
    ),
}

ROLES = ["planner", "splitter", "scaler", "subagent", "evaluator", "coordinator", "reflection", "citation"]


@dataclass(frozen=True)
class Connection:
    """Where to send requests for one provider."""

    base_url: str
    api_key: str
    max_output_tokens: int


@dataclass
class RoleConfig:
    model: str = ""  # empty = the default model
    provider: str = ""  # empty = the default provider
    temperature: float = 0.2
    # Optional thinking budget (e.g. "low"); omitted from the request when unset.
    reasoning_effort: str | None = None

    def to_dict(self) -> dict[str, str]:
        out = {}
        if self.provider:
            out["provider"] = self.provider
        if self.model:
            out["model"] = self.model
        if self.reasoning_effort:
            out["reasoning_effort"] = self.reasoning_effort
        return out


@dataclass
class AppConfig:
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    default_model: str = ""
    provider: str = ""  # a preset, a name under `providers:`, or "custom"
    # Settings per provider: {"openai": {"api_key": ..., "base_url": ...}}
    providers: dict[str, dict[str, str]] = field(default_factory=dict)
    quality_threshold: float | None = None  # None = use the research depth's value
    max_sources_per_domain: int = 5
    context_compress_retries: int = 1
    keep_tool_results: int = 5
    max_evidence_tokens: int = 8000
    max_evidence_per_item: int = 3000
    source_type_quotas: dict[str, int] = field(default_factory=lambda: {"document": 3, "web": 8})
    min_source_per_type: dict[str, int] = field(default_factory=lambda: {"document": 1, "web": 2})
    log_level: str = "info"
    output_language: str = "auto"
    # LLM request limits
    max_output_tokens: int = 0  # 0 = the provider's limit
    max_concurrent_llm: int = 8
    requests_per_minute: int = 0  # 0 = no pacing
    # USD per million tokens, e.g. {"my-model": {"input": 1.0, "output": 4.0}}
    prices: dict[str, dict[str, float]] = field(default_factory=dict)
    # Document library
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    contextual_chunks: bool = False
    roles: dict[str, RoleConfig] = field(default_factory=dict)
    agentic_rag_enabled: bool = True

    def get_role(self, name: str) -> RoleConfig:
        return self.roles.get(name) or RoleConfig()

    def provider_names(self) -> list[str]:
        """Presets first, then the user's own entries."""
        return list(dict.fromkeys([*PROVIDER_PRESETS, *self.providers, self.provider]))

    def connect(self, provider: str = "") -> Connection:
        """Resolve a provider name to its endpoint and key."""
        if not provider or provider == self.provider:
            preset = PROVIDER_PRESETS.get(self.provider)
            limit = self.max_output_tokens or (preset.max_output_tokens if preset else 16000)
            return Connection(self.base_url, self.api_key, limit)
        preset = PROVIDER_PRESETS.get(provider)
        own = self.providers.get(provider) or {}
        if preset is None and not own.get("base_url"):
            raise ValueError(
                f"Unknown LLM provider '{provider}'. Use one of {', '.join(PROVIDER_PRESETS)}, "
                f"or give it a base_url under providers.{provider} in config.yaml."
            )
        base_url = own.get("base_url") or preset.base_url
        return Connection(
            base_url,
            own.get("api_key") or _environment_key(preset, base_url),
            self.max_output_tokens or (preset.max_output_tokens if preset else 16000),
        )

    def to_dict(self) -> dict:
        return {
            "base_url": self.base_url,
            "api_key": self.api_key,
            "default_model": self.default_model,
            "quality_threshold": self.quality_threshold,
            "context_compress_retries": self.context_compress_retries,
            "keep_tool_results": self.keep_tool_results,
            "max_evidence_tokens": self.max_evidence_tokens,
            "max_evidence_per_item": self.max_evidence_per_item,
            "source_type_quotas": self.source_type_quotas,
            "min_source_per_type": self.min_source_per_type,
            "log_level": self.log_level,
            "output_language": self.output_language,
            "agentic_rag_enabled": self.agentic_rag_enabled,
            "roles": {name: rc.to_dict() for name, rc in self.roles.items()},
        }


def _environment_key(preset: ProviderPreset | None, base_url: str) -> str:
    """The provider's key from the environment, only for that provider's own endpoint."""
    if preset is None or base_url != preset.base_url:
        return ""
    return next(filter(None, map(os.getenv, preset.key_env)), "")


def _resolve_env_vars(value: str) -> str:
    pattern = re.compile(r"\$\{(\w+)}")

    def _replace(match):
        return os.environ.get(match.group(1), "")

    return pattern.sub(_replace, value)


def _load_yaml_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with open(CONFIG_PATH) as f:
        raw = yaml.safe_load(f) or {}

    def _resolve(obj):
        if isinstance(obj, str):
            return _resolve_env_vars(obj)
        if isinstance(obj, dict):
            return {k: _resolve(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_resolve(v) for v in obj]
        return obj

    return _resolve(raw)


def _llm_section(yaml_cfg: dict) -> dict:
    """Return the ``llm:`` settings, accepting ``default:`` as an older name for it."""
    return yaml_cfg.get("llm") or yaml_cfg.get("default") or {}


def load_config() -> AppConfig:
    yaml_cfg = _load_yaml_config()
    llm_cfg = _llm_section(yaml_cfg)
    providers = {
        name.lower(): entry or {} for name, entry in (yaml_cfg.get("providers") or {}).items()
    }

    provider = (os.getenv("LLM_PROVIDER") or llm_cfg.get("provider") or "").lower()
    own = providers.get(provider) or {}
    explicit_key = os.getenv("LLM_API_KEY") or llm_cfg.get("api_key") or own.get("api_key") or ""
    explicit_url = os.getenv("LLM_BASE_URL") or llm_cfg.get("base_url") or own.get("base_url") or ""
    if not provider and not explicit_key and not explicit_url:
        provider = next(
            (name for name, p in PROVIDER_PRESETS.items() if any(map(os.getenv, p.key_env))), "",
        )
    if provider and provider not in PROVIDER_PRESETS and not explicit_url:
        raise ValueError(
            f"Unknown LLM provider '{provider}'. Use one of {', '.join(PROVIDER_PRESETS)}, "
            "or set llm.base_url for another OpenAI-compatible endpoint."
        )
    if not provider and explicit_url:
        provider = next(
            (name for name, p in PROVIDER_PRESETS.items() if p.base_url == explicit_url), "custom",
        )
    provider = provider or "openai"
    preset = PROVIDER_PRESETS.get(provider)

    base_url = explicit_url or preset.base_url
    api_key = explicit_key or _environment_key(preset, base_url)
    default_model = (
        os.getenv("LLM_MODEL") or llm_cfg.get("model") or (preset.model if preset else "")
    )

    research_yaml = yaml_cfg.get("research", {}) or {}

    def _research_float(env_key: str, yaml_key: str, default: float | None) -> float | None:
        env_val = os.getenv(env_key)
        if env_val is not None:
            return float(env_val)
        yaml_val = research_yaml.get(yaml_key)
        if yaml_val is not None:
            return float(yaml_val)
        return default

    def _research_int(env_key: str, yaml_key: str, default: int) -> int:
        env_val = os.getenv(env_key)
        if env_val is not None:
            return int(env_val)
        yaml_val = research_yaml.get(yaml_key)
        if yaml_val is not None:
            return int(yaml_val)
        return default

    def _research_dict(env_key: str, yaml_key: str, default: dict) -> dict:
        env_val = os.getenv(env_key)
        if env_val is not None:
            try:
                import json as _json
                return _json.loads(env_val)
            except Exception:
                pass
        yaml_val = research_yaml.get(yaml_key)
        if yaml_val is not None and isinstance(yaml_val, dict):
            return yaml_val
        return default

    cfg = AppConfig(
        base_url=base_url,
        api_key=api_key,
        default_model=default_model,
        provider=provider,
        providers=providers,
        quality_threshold=_research_float("QUALITY_THRESHOLD", "quality_threshold", None),
        max_sources_per_domain=_research_int("MAX_SOURCES_PER_DOMAIN", "max_sources_per_domain", 5),
        context_compress_retries=_research_int("CONTEXT_COMPRESS_RETRIES", "context_compress_retries", 1),
        keep_tool_results=_research_int("KEEP_TOOL_RESULTS", "keep_tool_results", 5),
        max_evidence_tokens=_research_int("MAX_EVIDENCE_TOKENS", "max_evidence_tokens", 8000),
        max_evidence_per_item=_research_int("MAX_EVIDENCE_PER_ITEM", "max_evidence_per_item", 3000),
        source_type_quotas=_research_dict("SOURCE_TYPE_QUOTAS", "source_type_quotas", {"document": 3, "web": 8}),
        min_source_per_type=_research_dict("MIN_SOURCE_PER_TYPE", "min_source_per_type", {"document": 1, "web": 2}),
        log_level=(
            os.getenv("LOG_LEVEL")
            or research_yaml.get("log_level", "")
            or "info"
        ).lower(),
        output_language=(
            os.getenv("OUTPUT_LANGUAGE")
            or research_yaml.get("output_language", "")
            or "auto"
        ).lower(),
        max_output_tokens=int(
            os.getenv("MAX_OUTPUT_TOKENS") or llm_cfg.get("max_output_tokens") or 0
        ),
        max_concurrent_llm=max(1, int(
            os.getenv("MAX_CONCURRENT_LLM") or llm_cfg.get("max_concurrent") or 8
        )),
        requests_per_minute=int(
            os.getenv("LLM_REQUESTS_PER_MINUTE") or llm_cfg.get("requests_per_minute") or 0
        ),
        prices=llm_cfg.get("prices") or {},
        embedding_model=(
            os.getenv("EMBEDDING_MODEL")
            or (yaml_cfg.get("library") or {}).get("embedding_model")
            or "BAAI/bge-small-zh-v1.5"
        ),
        contextual_chunks=(yaml_cfg.get("library") or {}).get("contextual_chunks", False) is True,
        agentic_rag_enabled=(
            os.getenv("AGENTIC_RAG_ENABLED", "").lower() in ("1", "true", "yes")
            or research_yaml.get("agentic_rag_enabled", False) is True
        ),
    )

    yaml_roles = yaml_cfg.get("roles", {}) or {}
    for role in ROLES:
        env_pfx = role.upper()
        role_yaml = yaml_roles.get(role) or {}
        entry = RoleConfig(
            model=os.getenv(f"{env_pfx}_MODEL") or role_yaml.get("model") or "",
            provider=(role_yaml.get("provider") or "").lower(),
            reasoning_effort=role_yaml.get("reasoning_effort"),
        )
        if entry.to_dict():
            cfg.roles[role] = entry

    return cfg


def save_config(cfg: AppConfig) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            existing = yaml.safe_load(f) or {}

    # Write only what changed, so a key that comes from the environment (or a ${VAR}
    # reference to one) is not copied into the file.
    current = load_config()
    changed = {
        yaml_key: getattr(cfg, attr)
        for yaml_key, attr in (
            ("provider", "provider"), ("base_url", "base_url"), ("api_key", "api_key"),
            ("model", "default_model"),
        )
        if getattr(cfg, attr) != getattr(current, attr)
    }
    if changed:
        existing["llm"] = {**(_llm_section(existing)), **changed}
        if "provider" in changed:
            # llm.base_url and llm.api_key belong to the old provider, so file them under it.
            # The new provider brings its own.
            kept = {k: existing["llm"].pop(k) for k in ("base_url", "api_key")
                    if existing["llm"].get(k)}
            if kept:
                stored = existing.setdefault("providers", {})
                stored[current.provider] = {**kept, **(stored.get(current.provider) or {})}
    for name, entry in cfg.providers.items():
        updates = {k: v for k, v in entry.items() if v != current.providers.get(name, {}).get(k)}
        if updates:
            stored = existing.setdefault("providers", {})
            stored[name] = {**(stored.get(name) or {}), **updates}
    existing["roles"] = {name: rc.to_dict() for name, rc in cfg.roles.items()}
    existing["research"] = {
        **(existing.get("research") or {}),
        "quality_threshold": cfg.quality_threshold,
        "context_compress_retries": cfg.context_compress_retries,
        "keep_tool_results": cfg.keep_tool_results,
        "max_evidence_tokens": cfg.max_evidence_tokens,
        "max_evidence_per_item": cfg.max_evidence_per_item,
        "source_type_quotas": cfg.source_type_quotas,
        "min_source_per_type": cfg.min_source_per_type,
        "log_level": cfg.log_level,
        "output_language": cfg.output_language,
        "agentic_rag_enabled": cfg.agentic_rag_enabled,
    }

    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(existing, f, default_flow_style=False, allow_unicode=True)
    CONFIG_PATH.chmod(0o600)  # it can hold API keys


_config: AppConfig | None = None


def get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reload_config() -> AppConfig:
    global _config
    _config = load_config()
    return _config
