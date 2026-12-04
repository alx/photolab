"""CLI behaviour, tested through main() in-process (fast, no camera)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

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


# -- depth / bokeh wiring ---------------------------------------------------

def _bokeh_recipe(tmp_path):
    recipe = tmp_path / "bokeh.toml"
    recipe.write_text(
        '[recipe]\nname = "portrait"\n\n[[stages]]\nname = "bokeh"\nstrength = 10.0\n'
    )
    return recipe


def test_bokeh_preset_fails_loudly_without_a_depth_backend(tmp_path, capsys):
    """A bokeh stage with no depth model must refuse, not invent geometry."""
    out = tmp_path / "s.jpg"
    rc = main(["capture", "--fake", "--size", "64x48", "-o", str(out),
               "--recipe", str(_bokeh_recipe(tmp_path))])
    assert rc == 1
    assert "depth backend" in capsys.readouterr().err


def test_capture_allows_explicit_synthetic_depth(tmp_path):
    out = tmp_path / "s.jpg"
    assert main(["capture", "--fake", "--size", "64x48", "-o", str(out),
                 "--recipe", str(_bokeh_recipe(tmp_path)),
                 "--allow-synthetic-depth"]) == 0
    assert out.exists()


def test_missing_depth_model_fails_before_capture(tmp_path, capsys):
    out = tmp_path / "s.jpg"
    rc = main(["capture", "-o", str(out), "--depth-model", str(tmp_path / "nope.onnx")])
    assert rc == 1
    assert "depth model not found" in capsys.readouterr().err
    assert not out.exists()


def test_process_accepts_depth_flags(tmp_path, capsys):
    """The batch path needs the same escape hatch as capture, or bokeh is unusable."""
    src = tmp_path / "in.png"
    main(["capture", "--fake", "--size", "32x24", "-o", str(src)])
    capsys.readouterr()
    out = tmp_path / "out.jpg"
    assert main(["process", str(src), "-o", str(out),
                 "--recipe", str(_bokeh_recipe(tmp_path)),
                 "--allow-synthetic-depth"]) == 0
    assert out.exists()


def test_portrait_preset_exists_and_uses_bokeh(capsys):
    assert main(["presets", "portrait"]) == 0
    out = capsys.readouterr().out
    assert 'name = "bokeh"' in out


def test_every_shipped_preset_is_valid(capsys):
    """A preset that cannot construct its stages is a broken promise."""
    assert main(["presets", "--dry-run"]) == 0
    assert "portrait" in capsys.readouterr().out


# -- measure / corpus -------------------------------------------------------

CORPUS = Path(__file__).parent / "fixtures" / "corpus"


def test_measure_prints_a_table_for_a_real_frame(capsys):
    shot = CORPUS / "mid.png"
    if not shot.is_file():
        pytest.skip("corpus not captured")
    assert main(["measure", str(shot)]) == 0
    out = capsys.readouterr().out
    assert "mid.png" in out
    assert "luma" in out and "noise" in out


def test_measure_json_is_machine_readable(capsys):
    shot = CORPUS / "mid.png"
    if not shot.is_file():
        pytest.skip("corpus not captured")
    assert main(["measure", str(shot), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["hf_noise"] > 0.0  # a real frame is never perfectly clean
    assert rows[0]["width"] == 1920


def test_measure_compare_reports_direction(tmp_path, capsys):
    shot = CORPUS / "mid.png"
    if not shot.is_file():
        pytest.skip("corpus not captured")
    # Work in tmp_path: a test must never leave artefacts in the committed corpus.
    src = tmp_path / "shot.png"
    shutil.copyfile(shot, src)
    brighter = tmp_path / "brighter.png"

    assert main(["process", str(src), "-o", str(brighter), "--preset", "brighter"]) == 0
    assert main(["measure", "--compare", str(src), str(brighter)]) == 0
    out = capsys.readouterr().out
    assert "mean_luma" in out
    assert "+" in out  # brighter really did go up


def test_measure_without_inputs_explains_itself(capsys):
    assert main(["measure"]) == 1
    assert "give some images" in capsys.readouterr().err


def test_measure_missing_file_is_a_clear_error(tmp_path, capsys):
    assert main(["measure", str(tmp_path / "nope.png")]) == 1


# -- bench ------------------------------------------------------------------

def test_bench_without_a_model_says_what_is_missing(tmp_path, capsys):
    """The command must explain itself rather than exit 0 having done nothing."""
    rc = main(["bench", "anything.png"])
    assert rc == 2
    assert "depth-model" in capsys.readouterr().err


def test_bench_refuses_a_missing_model(tmp_path):
    shot = CORPUS / "mid.png"
    if not shot.is_file():
        pytest.skip("corpus not captured")
    # main() turns file errors into exit code 1 and a logged message, rather
    # than a traceback; that is the convention every other command follows.
    assert main(["bench", str(shot), "--depth-model", str(tmp_path / "nope.onnx")]) == 1


# -- degrade ----------------------------------------------------------------

def test_degrade_writes_a_ladder(tmp_path, capsys):
    shot = CORPUS / "mid.png"
    if not shot.is_file():
        pytest.skip("corpus not captured")
    assert main(["degrade", str(shot), "--outdir", str(tmp_path),
                 "--levels", "mild,severe"]) == 0
    assert (tmp_path / "clean.png").is_file()
    assert (tmp_path / "mild.png").is_file()
    assert (tmp_path / "severe.png").is_file()
    assert not (tmp_path / "jpeg.png").exists(), "--levels must filter"
    out = capsys.readouterr().out
    assert "sharpness" in out


def test_degrade_rejects_an_unknown_level(tmp_path):
    shot = CORPUS / "mid.png"
    if not shot.is_file():
        pytest.skip("corpus not captured")
    assert main(["degrade", str(shot), "--outdir", str(tmp_path),
                 "--levels", "nonsense"]) == 1


def test_degrade_refuses_a_missing_reference(tmp_path):
    assert main(["degrade", str(tmp_path / "nope.png"), "--outdir", str(tmp_path)]) == 1


def test_degrade_warns_when_the_reference_is_already_soft(tmp_path, caplog):
    """The check that catches a bad reference: if the most damaged rung is not
    softer than the clean file, the input was soft to begin with and every
    restorer would score identically."""
    import logging

    shot = CORPUS / "mid.png"
    if not shot.is_file():
        pytest.skip("corpus not captured")
    with caplog.at_level(logging.WARNING, logger="photolab"):
        assert main(["degrade", str(shot), "--outdir", str(tmp_path),
                     "--levels", "mild"]) == 0

    # The check is conditional by design: it fires only when the last level is
    # not softer than the reference. Assert the relationship it guards, not
    # that a warning always appears.
    from photolab.capture.file import FileBackend
    from photolab.metrics import measure as measure_buf

    clean = measure_buf(FileBackend([str(tmp_path / "clean.png")]).grab()).sharpness
    mild = measure_buf(FileBackend([str(tmp_path / "mild.png")]).grab()).sharpness
    warned = "not measurably softer" in caplog.text
    assert warned == (mild >= clean), (
        f"warning fired={warned} but clean={clean} mild={mild}"
    )
