"""CLI behaviour, tested through main() in-process (fast, no camera)."""

from __future__ import annotations

import json

import pytest

from photolab.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "photolab" in capsys.readouterr().out


def test_list_stages_prints_registry(capsys):
    assert main(["list-stages"]) == 0
    out = capsys.readouterr().out
    assert "passthrough" in out
    assert "expose" in out


def test_presets_lists_names(capsys):
    assert main(["presets"]) == 0
    out = capsys.readouterr().out
    assert "neutral" in out
    assert "brighter" in out


def test_presets_shows_toml(capsys):
    assert main(["presets", "brighter"]) == 0
    out = capsys.readouterr().out
    assert "[recipe]" in out
    assert 'name = "expose"' in out


def test_presets_unknown_fails(capsys):
    assert main(["presets", "nope"]) == 1
    assert "not found" in capsys.readouterr().err


def test_capture_fake_writes_file(tmp_path):
    out = tmp_path / "shot.jpg"
    assert main(["capture", "--fake", "--size", "64x48", "-o", str(out)]) == 0
    assert out.exists()
    assert out.stat().st_size > 0


def test_capture_words_no_hardware_on_dry_run(tmp_path):
    """--dry-run must not open the camera, so it works on a machine without one."""
    out = tmp_path / "shot.jpg"
    assert main(["capture", "--device", "/dev/definitely-not-a-camera",
                 "-o", str(out), "--dry-run"]) == 0
    assert not out.exists()


def test_capture_dry_run_prints_recipe(capsys, tmp_path):
    assert main(["capture", "--preset", "brighter",
                 "-o", str(tmp_path / "x.jpg"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "recipe: brighter" in out
    assert "expose" in out


def test_capture_dumps_stages(tmp_path):
    dump = tmp_path / "dumps"
    assert main(["capture", "--fake", "--size", "32x24",
                 "-o", str(tmp_path / "s.jpg"), "--dump-stages", str(dump)]) == 0
    assert (dump / "00-capture.jpg").exists()


def test_capture_writes_sidecar(tmp_path):
    out = tmp_path / "s.jpg"
    main(["capture", "--fake", "-o", str(out)])
    side = out.with_suffix(".jpg.json")
    assert side.exists()
    doc = json.loads(side.read_text())
    assert "recipe" in doc and "trace" in doc


def test_capture_keep_raw(tmp_path):
    out = tmp_path / "s.jpg"
    main(["capture", "--fake", "-o", str(out), "--keep-raw"])
    assert (tmp_path / "s.raw.jpg").exists()


def test_capture_bad_size(tmp_path, capsys):
    assert main(["capture", "--fake", "--size", "big", "-o", str(tmp_path / "x.jpg")]) == 1
    assert "--size" in capsys.readouterr().err


def test_process_single_input(tmp_path):
    src = tmp_path / "in.png"
    main(["capture", "--fake", "-o", str(src)])
    dst = tmp_path / "out.jpg"
    assert main(["process", str(src), "-o", str(dst)]) == 0
    assert dst.exists()


def test_process_directory_batch(tmp_path):
    srcs = tmp_path / "src"
    srcs.mkdir()
    for i in range(3):
        main(["capture", "--fake", "--size", "16x16", "-o", str(srcs / f"{i}.png")])

    dsts = tmp_path / "out"
    assert main(["process", str(srcs), "-o", str(dsts)]) == 0
    assert len(list(dsts.glob("*.edited.jpg"))) == 3


def test_process_dry_run_lists_plan(capsys, tmp_path):
    src = tmp_path / "in.png"
    main(["capture", "--fake", "-o", str(src)])
    assert main(["process", str(src), "-o", str(tmp_path / "o/"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "inputs: 1" in out
    assert "->" in out


def test_process_missing_input_fails(capsys, tmp_path):
    assert main(["process", str(tmp_path / "nope.png")]) == 1
    assert "not found" in capsys.readouterr().err


def test_recipe_file_is_applied(tmp_path):
    recipe = tmp_path / "r.toml"
    recipe.write_text('[recipe]\nname = "flat"\n\n[[stages]]\nname = "expose"\nev = 1.0\n')
    src = tmp_path / "in.png"
    main(["capture", "--fake", "-o", str(src)])
    dst = tmp_path / "out.jpg"
    assert main(["process", str(src), "--recipe", str(recipe), "-o", str(dst)]) == 0
    doc = json.loads(dst.with_suffix(".jpg.json").read_text())
    assert doc["recipe"]["name"] == "flat"


def test_invalid_recipe_reports_error(tmp_path, capsys):
    recipe = tmp_path / "bad.toml"
    recipe.write_text('[recipe]\nname = "x"\n\n[[stages]]\nname = "no-such-stage"\n')
    src = tmp_path / "in.png"
    main(["capture", "--fake", "-o", str(src)])
    assert main(["process", str(src), "--recipe", str(recipe)]) == 1
    assert "unknown stage" in capsys.readouterr().err


@pytest.mark.camera
def test_capture_from_real_camera(tmp_path):
    out = tmp_path / "real.jpg"
    assert main(["capture", "-o", str(out), "--size", "640x480"]) == 0
    assert out.exists()
