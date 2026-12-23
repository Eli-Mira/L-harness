"""Configuration resolution for lean.

Precedence (first hit wins): CLI overrides > environment > config.toml > defaults.

- Env vars: ``LEAN_BASE_URL``, ``LEAN_API_KEY``, ``LEAN_MODEL``,
  ``LEAN_PROTOCOL`` (``auto``/``text``/``native``), ``LEAN_WINDOW``,
  ``LEAN_KEY_FILE`` and ``LEAN_GATEWAY_KEY`` (both: path to a key file).
- Config file: ``$XDG_CONFIG_HOME/lean/config.toml`` (or ``~/.config/lean/``),
  parsed with stdlib ``tomllib``. Shape::

      [gateway]
      base_url = "http://127.0.0.1:8791/v1"
      model = "uncensored-auto"
      protocol = "auto"
      window = 32768

      [models."uncensored-auto"]
      window = 32768
      protocol = "auto"

- API key, in order: ``LEAN_API_KEY`` env, then key files
  (``LEAN_GATEWAY_KEY`` path, ``LEAN_KEY_FILE`` path, ``<config>/gateway.key``,
  ``~/.config/uncensored-router.key``), then ``[gateway] api_key`` in
  config.toml. The key is never logged and is redacted from ``repr``.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_BASE_URL = "http://127.0.0.1:8791/v1"
DEFAULT_MODEL = "uncensored-auto"
DEFAULT_PROTOCOL = "auto"  # M3: capability probe decides; text is the fallback
DEFAULT_WINDOW = 32768


class ConfigError(Exception):
    """Raised when configuration is present but invalid."""


def config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "lean"


def data_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "lean"


def sessions_dir() -> Path:
    return data_dir() / "sessions"


@dataclass
class Config:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_MODEL
    protocol: str = DEFAULT_PROTOCOL
    window: int = DEFAULT_WINDOW

    def __repr__(self) -> str:
        key = "***" if self.api_key else ""
        return (
            f"Config(base_url={self.base_url!r}, api_key={key!r}, "
            f"model={self.model!r}, protocol={self.protocol!r}, window={self.window!r})"
        )


def _load_toml(path: Path) -> dict:
    try:
        raw = path.read_bytes()
    except (OSError, FileNotFoundError):
        return {}
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"invalid config.toml at {path}: {exc}") from exc


def _read_key_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, FileNotFoundError):
        return ""


def load_config(
    *,
    overrides: Mapping[str, object] | None = None,
    env: Mapping[str, str] | None = None,
    config_home: Path | None = None,
) -> Config:
    """Resolve configuration. ``overrides`` uses Config field names (CLI flags)."""
    environ: Mapping[str, str] = os.environ if env is None else env
    overrides = overrides or {}
    home = Path(config_home) if config_home is not None else config_dir()
    toml = _load_toml(home / "config.toml")
    gateway = toml.get("gateway", {}) if isinstance(toml.get("gateway", {}), dict) else {}

    def pick(field: str, env_name: str, toml_value: object, default: object) -> object:
        if overrides.get(field) is not None:
            return overrides[field]
        env_value = environ.get(env_name)
        if env_value:
            return env_value
        if toml_value is not None:
            return toml_value
        return default

    model = str(pick("model", "LEAN_MODEL", gateway.get("model"), DEFAULT_MODEL))

    per_model: dict = {}
    models_table = toml.get("models", {})
    if isinstance(models_table, dict) and isinstance(models_table.get(model), dict):
        per_model = models_table[model]

    protocol = str(
        pick("protocol", "LEAN_PROTOCOL", per_model.get("protocol", gateway.get("protocol")), DEFAULT_PROTOCOL)
    )
    base_url = str(pick("base_url", "LEAN_BASE_URL", gateway.get("base_url"), DEFAULT_BASE_URL))

    window_raw = pick("window", "LEAN_WINDOW", per_model.get("window", gateway.get("window")), DEFAULT_WINDOW)
    try:
        window = int(window_raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"LEAN_WINDOW must be an integer, got {window_raw!r}") from exc

    api_key = str(overrides.get("api_key") or "")
    if not api_key:
        api_key = environ.get("LEAN_API_KEY", "")
    if not api_key:
        candidates: list[Path] = []
        gateway_key_env = environ.get("LEAN_GATEWAY_KEY", "")
        if gateway_key_env:
            candidates.append(Path(gateway_key_env))
        key_file_env = environ.get("LEAN_KEY_FILE", "")
        if key_file_env:
            candidates.append(Path(key_file_env))
        candidates.append(home / "gateway.key")
        candidates.append(home.parent / "uncensored-router.key")
        for candidate in candidates:
            api_key = _read_key_file(candidate)
            if api_key:
                break
    if not api_key and gateway.get("api_key"):
        api_key = str(gateway["api_key"])

    return Config(base_url=base_url, api_key=api_key, model=model, protocol=protocol, window=window)
