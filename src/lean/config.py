"""Configuration resolution for lean.

Precedence (first hit wins): CLI overrides > environment > config.toml > defaults.

- Env vars: ``LEAN_BASE_URL``, ``LEAN_API_KEY``, ``LEAN_MODEL``,
  ``LEAN_PROTOCOL`` (``auto``/``text``/``native``), ``LEAN_WINDOW``,
  ``LEAN_KEY_FILE`` and ``LEAN_GATEWAY_KEY`` (both: path to a key file),
  ``LEAN_ROUTER_AUTO_START``, ``LEAN_ROUTER_STOP_ON_EXIT``,
  ``LEAN_ROUTER_START_COMMAND``, ``LEAN_ROUTER_STOP_COMMAND``,
  ``LEAN_ROUTER_HEALTH_TIMEOUT``.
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
import shlex
import tomllib
from dataclasses import dataclass, field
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


DEFAULT_ROUTER_START_COMMAND = "uncensored-router start"
DEFAULT_ROUTER_STOP_COMMAND = "uncensored-router stop"
DEFAULT_ROUTER_HEALTH_TIMEOUT = 30.0


@dataclass
class Config:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_MODEL
    protocol: str = DEFAULT_PROTOCOL
    window: int = DEFAULT_WINDOW
    router_auto_start: bool = True
    router_stop_on_exit: bool = True
    router_start_command: str = DEFAULT_ROUTER_START_COMMAND
    router_stop_command: str = DEFAULT_ROUTER_STOP_COMMAND
    router_health_timeout: float = DEFAULT_ROUTER_HEALTH_TIMEOUT
    mcp_servers: dict = field(default_factory=dict)
    subagents_model: str | None = None
    subagents_max_turns: int = 8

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


def _config_bool(value: object, source: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    raise ConfigError(f"{source} must be a boolean (true/false), got {value!r}")


def _config_float(value: object, source: str) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{source} must be a number, got {value!r}") from exc


def _config_command(value: object, source: str) -> str:
    if isinstance(value, list):
        return shlex.join(str(part) for part in value)
    if isinstance(value, str):
        return value
    raise ConfigError(f"{source} must be a string or list of strings, got {value!r}")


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

    router_table = toml.get("router", {})
    if not isinstance(router_table, dict):
        router_table = {}

    def pick_router(field: str, env_name: str, toml_key: str, default: object):
        if overrides.get(field) is not None:
            return overrides[field], field
        env_value = environ.get(env_name)
        if env_value:
            return env_value, env_name
        if toml_key in router_table:
            return router_table[toml_key], f"config.toml [router] {toml_key}"
        return default, field

    auto_raw, auto_src = pick_router("router_auto_start", "LEAN_ROUTER_AUTO_START", "auto_start", True)
    stop_raw, stop_src = pick_router("router_stop_on_exit", "LEAN_ROUTER_STOP_ON_EXIT", "stop_on_exit", True)
    start_raw, start_src = pick_router(
        "router_start_command", "LEAN_ROUTER_START_COMMAND", "start_command", DEFAULT_ROUTER_START_COMMAND
    )
    stop_cmd_raw, stop_cmd_src = pick_router(
        "router_stop_command", "LEAN_ROUTER_STOP_COMMAND", "stop_command", DEFAULT_ROUTER_STOP_COMMAND
    )
    health_raw, health_src = pick_router(
        "router_health_timeout", "LEAN_ROUTER_HEALTH_TIMEOUT", "health_timeout", DEFAULT_ROUTER_HEALTH_TIMEOUT
    )

    mcp_servers: dict = {}
    mcp_table = toml.get("mcp", {})
    if isinstance(mcp_table, dict):
        for server_name, raw_server in mcp_table.items():
            if not isinstance(raw_server, dict):
                raise ConfigError(f"config.toml [mcp.{server_name}] must be a table")
            command_value = raw_server.get("command", [])
            if isinstance(command_value, str):
                command_parts = shlex.split(command_value)
            elif isinstance(command_value, list):
                command_parts = [str(part) for part in command_value]
            else:
                raise ConfigError(f"config.toml [mcp.{server_name}] command must be a string or list")
            args_value = raw_server.get("args", [])
            allow_value = raw_server.get("env_allow", [])
            if not isinstance(args_value, list) or not isinstance(allow_value, list):
                raise ConfigError(f"config.toml [mcp.{server_name}] args/env_allow must be lists")
            mcp_servers[str(server_name)] = {
                "command": command_parts,
                "args": [str(a) for a in args_value],
                "env_allow": [str(a) for a in allow_value],
                "timeout": _config_float(
                    raw_server.get("timeout", 30.0), f"config.toml [mcp.{server_name}] timeout"
                ),
            }

    subagents_table = toml.get("subagents", {})
    if not isinstance(subagents_table, dict):
        subagents_table = {}
    sub_model_value = overrides.get("subagents_model") or environ.get("LEAN_SUBAGENT_MODEL") or subagents_table.get("model")
    sub_turns_raw = (
        overrides.get("subagents_max_turns")
        or environ.get("LEAN_SUBAGENT_MAX_TURNS")
        or subagents_table.get("max_turns", 8)
    )
    try:
        subagents_max_turns = int(sub_turns_raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"LEAN_SUBAGENT_MAX_TURNS must be an integer, got {sub_turns_raw!r}"
        ) from exc

    return Config(
        mcp_servers=mcp_servers,
        subagents_model=str(sub_model_value) if sub_model_value else None,
        subagents_max_turns=subagents_max_turns,
        base_url=base_url,
        api_key=api_key,
        model=model,
        protocol=protocol,
        window=window,
        router_auto_start=_config_bool(auto_raw, auto_src),
        router_stop_on_exit=_config_bool(stop_raw, stop_src),
        router_start_command=_config_command(start_raw, start_src),
        router_stop_command=_config_command(stop_cmd_raw, stop_cmd_src),
        router_health_timeout=_config_float(health_raw, health_src),
    )
