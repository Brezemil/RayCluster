# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""YAML configuration and dotenv adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from dotenv import load_dotenv


def load_env_file(env_path: Path | None = None) -> None:
    """Load environment variables from ``.env`` if present without exposing values."""
    if env_path is not None and env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)
        return
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)


def read_yaml_dict(yaml_path: Path) -> dict[str, Any]:
    """Load a YAML configuration mapping cleanly into a plain dictionary."""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Config YAML not found: {yaml_path}")
    data: Any = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(data).__name__}")
    return dict(data)
