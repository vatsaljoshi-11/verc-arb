from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class AppConfig:
    """Thin typed wrapper around nested project configuration."""

    values: dict[str, Any]
    root: Path

    def get(self, dotted_path: str, default: Any = None) -> Any:
        node: Any = self.values
        for part in dotted_path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted_path: str) -> Any:
        value = self.get(dotted_path)
        if value is None:
            raise KeyError(f"Missing required config key: {dotted_path}")
        return value

    def path(self, dotted_path: str) -> Path:
        value = Path(str(self.require(dotted_path)))
        return value if value.is_absolute() else self.root / value


def load_config(
    default_path: str | Path = "configs/default.yaml",
    override_path: str | Path | None = None,
    root: str | Path | None = None,
) -> AppConfig:
    """Load YAML configuration, optionally merging a local override."""
    root_path = Path(root) if root is not None else Path.cwd()
    default_file = Path(default_path)
    if not default_file.is_absolute():
        default_file = root_path / default_file

    with default_file.open("r", encoding="utf-8") as fh:
        values = yaml.safe_load(fh) or {}

    if override_path:
        override_file = Path(override_path)
        if not override_file.is_absolute():
            override_file = root_path / override_file
        if override_file.exists():
            with override_file.open("r", encoding="utf-8") as fh:
                values = _deep_merge(values, yaml.safe_load(fh) or {})

    return AppConfig(values=values, root=root_path)

