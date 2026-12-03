"""Recipes: the ordered list of stages plus their parameters.

A recipe is TOML so it can be hand-edited, diffed and copied in bug reports::

    [recipe]
    name = "iphone-standard"

    [[stages]]
    name = "denoise"
    strength = 0.6

    [[stages]]
    name = "tonemap"
    curve = "filmic"

Resolution order for `--preset NAME`:

1. ``$XDG_CONFIG_HOME/photolab/presets/NAME.toml``  (user override wins)
2. ``<package>/pipeline/presets/NAME.toml``          (shipped presets)
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from photolab.pipeline.base import Pipeline, make_stage

log = logging.getLogger(__name__)

SHIPPED_PRESET_DIR = Path(__file__).parent / "pipeline" / "presets"


def config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "photolab"


def user_preset_dir() -> Path:
    return config_home() / "presets"


def calibration_dir() -> Path:
    return config_home() / "calibration"


@dataclass
class Recipe:
    name: str = "custom"
    stages: list[dict[str, Any]] = field(default_factory=list)

    def to_pipeline(self) -> Pipeline:
        pipe = Pipeline()
        for spec in self.stages:
            spec = dict(spec)
            stage_name = spec.pop("name", None)
            if stage_name is None:
                raise ValueError(f"stage entry missing 'name': {spec!r}")
            pipe.add(make_stage(stage_name, **spec))
        return pipe

    def to_toml(self) -> str:
        """Serialise back to TOML (small hand-rolled writer: keeps deps to zero)."""
        lines = ["[recipe]", f'name = "{self.name}"', ""]
        for spec in self.stages:
            lines.append("[[stages]]")
            for key, value in spec.items():
                lines.append(f"{key} = {_toml_value(value)}")
            lines.append("")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "stages": [dict(s) for s in self.stages]}


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot serialise {value!r} to TOML")


def load_recipe(path: str | Path) -> Recipe:
    path = Path(path)
    with path.open("rb") as fh:
        doc = tomllib.load(fh)
    return _from_doc(doc, default_name=path.stem)


def load_preset(name: str) -> Recipe:
    for directory in (user_preset_dir(), SHIPPED_PRESET_DIR):
        candidate = directory / f"{name}.toml"
        if candidate.is_file():
            log.debug("preset %r resolved to %s", name, candidate)
            return load_recipe(candidate)
    raise FileNotFoundError(
        f"preset {name!r} not found. Looked in:\n  "
        + "\n  ".join(str(d / f'{name}.toml') for d in (user_preset_dir(), SHIPPED_PRESET_DIR))
        + f"\nAvailable: {', '.join(list_presets()) or '(none)'}"
    )


def list_presets() -> list[str]:
    names: dict[str, Path] = {}
    for directory in (SHIPPED_PRESET_DIR, user_preset_dir()):
        if directory.is_dir():
            for p in sorted(directory.glob("*.toml")):
                names[p.stem] = p  # user dir wins because it is read last
    return sorted(names)


def _from_doc(doc: dict[str, Any], default_name: str) -> Recipe:
    recipe_meta = doc.get("recipe", {})
    name = recipe_meta.get("name", default_name) if isinstance(recipe_meta, dict) else default_name
    raw_stages = doc.get("stages", [])
    if not isinstance(raw_stages, list):
        raise TypeError("'stages' must be an array of tables ([[stages]])")
    stages: list[dict[str, Any]] = []
    for entry in raw_stages:
        if not isinstance(entry, dict) or "name" not in entry:
            raise ValueError(f"each [[stages]] entry needs a 'name': {entry!r}")
        stages.append(dict(entry))
    return Recipe(name=name, stages=stages)


def neutral_recipe() -> Recipe:
    """Single-shot pipeline for M1: proves the plumbing, changes nothing."""
    return Recipe(name="neutral", stages=[{"name": "passthrough"}])
