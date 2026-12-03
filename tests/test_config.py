"""Recipe loading/saving round trips and presets."""

from __future__ import annotations

import pytest

from photolab.config import (
    Recipe,
    list_presets,
    load_preset,
    load_recipe,
    neutral_recipe,
)
from photolab.pipeline.base import available_stages


def test_neutral_recipe_is_single_passthrough():
    recipe = neutral_recipe()
    assert recipe.name == "neutral"
    assert recipe.stages == [{"name": "passthrough"}]


def test_shipped_presets_are_valid():
    for name in list_presets():
        recipe = load_preset(name)
        pipe = recipe.to_pipeline()          # raises if a stage is unknown
        assert len(pipe.stages) == len(recipe.stages)


def test_load_recipe_from_file(tmp_path):
    path = tmp_path / "r.toml"
    path.write_text(
        '[recipe]\nname = "test"\n\n'
        '[[stages]]\nname = "passthrough"\n\n'
        '[[stages]]\nname = "expose"\nev = 0.5\n'
    )
    recipe = load_recipe(path)
    assert recipe.name == "test"
    assert len(recipe.stages) == 2
    assert recipe.stages[1]["ev"] == 0.5


def test_recipe_defaults_name_to_filename(tmp_path):
    path = tmp_path / "myname.toml"
    path.write_text('[[stages]]\nname = "passthrough"\n')
    assert load_recipe(path).name == "myname"


def test_toml_roundtrip(tmp_path):
    original = Recipe(name="rt", stages=[
        {"name": "expose", "ev": 0.75, "enabled": True},
        {"name": "passthrough", "enabled": False, "tag": "a\"quoted\"", "count": 3},
    ])
    path = tmp_path / "rt.toml"
    path.write_text(original.to_toml())
    back = load_recipe(path)
    assert back.name == original.name
    assert back.stages == original.stages


def test_toml_roundtrip_lists(tmp_path):
    original = Recipe(name="l", stages=[{"name": "x", "values": [1, 2.5, "s"]}])
    path = tmp_path / "l.toml"
    path.write_text(original.to_toml())
    assert load_recipe(path).stages == original.stages


def test_stage_without_name_is_rejected(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[[stages]]\nev = 1.0\n")
    with pytest.raises(ValueError, match="needs a 'name'"):
        load_recipe(path)


def test_stages_must_be_a_list(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text('[stages]\nname = "x"\n')
    with pytest.raises(TypeError, match="array of tables"):
        load_recipe(path)


def test_user_preset_overrides_shipped(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    user_dir = tmp_path / "photolab" / "presets"
    user_dir.mkdir(parents=True)
    (user_dir / "neutral.toml").write_text(
        '[recipe]\nname = "neutral"\n\n[[stages]]\nname = "expose"\nev = 2.0\n'
    )
    recipe = load_preset("neutral")
    assert recipe.stages == [{"name": "expose", "ev": 2.0}]


def test_unknown_preset_lists_alternatives(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Available"):
        load_preset("nope")


def test_registry_lists_passthrough_and_expose():
    names = available_stages()
    assert names == sorted(names)
    assert {"passthrough", "expose"} <= set(names)
