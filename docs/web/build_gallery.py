#!/usr/bin/env python3
"""Build a gallery of `ladder-severe` restorations from a folder of photos.

Answers a different question from `build.py`. That page shows what each stage
does; this one shows what happens to *real photographs* at one specific,
harsh degradations-and-repair setting:

    clean -> sigma 2.5 blur -> CodeFormer w=0.7

Three panels per photo: the source, the damaged version, and the restoration.
The middle panel is not an illustration -- it is the exact image the restorer
was given, which is the only way a reader can judge whether the third panel
recovered anything or invented it.

CodeFormer runs in a subprocess. It imports a trimmed `basicsr` that conflicts
with the one GFPGAN and Real-ESRGAN ship (docs/bench/codeformer.md), so loading
it in this process would poison any later model load. A subprocess also
contains the damage when it crashes.

Colour is checked on every result before it is written. That is not
defensive padding: an earlier version of this pipeline had a BGR/RGB swap
confined to the pasted face region, and **no luminance metric noticed** --
sharpness, Laplacian variance and identity all stayed plausible while a red
t-shirt came back blue. The check below is the one that would have caught it.

Usage:
    python docs/web/build_gallery.py --src DIR --out docs/web/gallery.html
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from photolab.capture.file import FileBackend
from photolab.degrade import Degradation, degrade, recovery_score
from photolab.metrics import measure

SEVERE = Degradation("severe", sigma=2.5)
CODE_FORMER_ROOT = Path("/tmp/CodeFormer")
CODE_FORMER_WEIGHTS = (
    Path.home() / "Documents/models/diffusion/facerestore_models/codeformer-v0.1.0.pth"
)
MAX_EDGE = 1600

# Colour drift that no longer counts as encoding noise. Measured channel deltas
# on a correct restoration are under 0.5 levels; the swap this guards against
# was 6.6. A threshold of 3 sits between them with room on both sides.
COLOUR_TOLERANCE = 3.0


_RESTORE_SCRIPT = r'''
import sys, cv2, torch
torch.set_grad_enabled(False)
from basicsr.utils import img2tensor, tensor2img
from torchvision.transforms.functional import normalize
from basicsr.utils.registry import ARCH_REGISTRY
from facelib.utils.face_restoration_helper import FaceRestoreHelper

src, dst, weights, w = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
net = ARCH_REGISTRY.get('CodeFormer')(dim_embd=512, codebook_size=1024,
    n_head=8, n_layers=9, connect_list=['32','64','128','256']).eval().cuda()
net.load_state_dict(torch.load(weights, map_location='cpu',
    weights_only=False)['params_ema'])

im = cv2.imread(src)
h = FaceRestoreHelper(1, face_size=512, crop_ratio=(1,1),
    det_model='retinaface_resnet50', device='cuda')
h.clean_all()
h.read_image(im)          # read_image expects BGR; do NOT convert first
h.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
h.align_warp_face()
if not h.cropped_faces:
    print('NO_FACE'); sys.exit(2)
for crop in h.cropped_faces:
    t = img2tensor(crop / 255., bgr2rgb=True, float32=True)
    normalize(t, (0.5,)*3, (0.5,)*3, inplace=True)
    out = net(t.unsqueeze(0).cuda(), w=w, adain=True)[0]
    h.add_restored_face(tensor2img(out, rgb2bgr=True, min_max=(-1, 1)))
h.get_inverse_affine(None)
cv2.imwrite(dst, h.paste_faces_to_input_image())
'''


def restore(src: Path, dst: Path, w: float = 0.7) -> bool:
    """Run CodeFormer in a subprocess. False when it finds no face."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(_RESTORE_SCRIPT)
        script = fh.name
    proc = subprocess.run(
        [sys.executable, script, str(src), str(dst),
         str(CODE_FORMER_WEIGHTS), str(w)],
        check=False, cwd=CODE_FORMER_ROOT, capture_output=True, text=True,
        timeout=900,
        env={**_clean_env(), "PYTHONPATH": str(CODE_FORMER_ROOT)},
    )
    if proc.returncode == 2 and "NO_FACE" in proc.stdout:
        return False
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1500:])
    return True


def _clean_env() -> dict[str, str]:
    import os
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    return env


def colour_drift(before: np.ndarray, after: np.ndarray) -> float:
    """Largest per-channel mean shift, in levels.

    A channel *swap* shows up here as a large value of both signs; a genuine
    recolouring shows up as one modest sign. Either way, above tolerance means
    something went wrong that the eye should not be asked to find.
    """
    b = before.reshape(-1, 3).mean(0).astype(float)
    a = after.reshape(-1, 3).mean(0).astype(float)
    return float(np.abs(a - b).max())


def prepare(path: Path, workdir: Path) -> dict | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > MAX_EDGE:
        s = MAX_EDGE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    clean = workdir / f"{path.stem}.clean.png"
    cv2.imwrite(str(clean), img)

    damaged = workdir / f"{path.stem}.severe.png"
    buf = degrade(FileBackend([str(clean)]).grab(), SEVERE)
    # ImageBuf.data is float32 in [0, 1]. Convert explicitly: cv2.imwrite
    # accepts a float array and silently falls back to uint8 by truncation,
    # which would quantise 0..1 to just {0, 1} and make the "blurred" panel a
    # black-and-white mess. The warning it printed was the only clue.
    cv2.imwrite(str(damaged), np.clip(buf.data * 255.0 + 0.5, 0, 255).astype(np.uint8))

    restored = workdir / f"{path.stem}.restored.png"
    if not restore(damaged, restored):
        return None

    a = cv2.imread(str(damaged))
    b = cv2.imread(str(restored))
    if a.shape != b.shape:
        return None
    drift = colour_drift(a, b)
    if drift > COLOUR_TOLERANCE:
        raise SystemExit(
            f"{path.name}: colour drift {drift:.1f} levels exceeds "
            f"{COLOUR_TOLERANCE} -- refusing to publish a mis-coloured result"
        )

    def m(p: Path):
        return measure(FileBackend([str(p)]).grab())

    mc, md, mr = m(clean), m(damaged), m(restored)
    fb = FileBackend([str(clean)])
    rec = recovery_score(fb.grab(), FileBackend([str(damaged)]).grab(),
                         FileBackend([str(restored)]).grab())

    # Detail relative to the clean original, not to the blurred frame. The
    # sharpness ratio shown above the panels is measured against the blur and
    # is therefore always flattering; this one can fall below 1.
    def _detail(p: Path) -> float:
        g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
        return float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean() ** 2)

    truth_ratio = _detail(restored) / max(_detail(clean), 1e-12)

    return {
        "stem": path.stem,
        "clean": clean,
        "severe": damaged,
        "restored": restored,
        "w": img.shape[1],
        "h": img.shape[0],
        "sharp_clean": mc.sharpness,
        "sharp_severe": md.sharpness,
        "sharp_restored": mr.sharpness,
        "colour_drift": drift,
        "ssim_restored": rec["ssim_restored"],
        "gap_closed": rec["gap_closed"],
        "truth_ratio": truth_ratio,
    }


CSS = """
  :root {
    --bg:#101114; --card:#181a1f; --line:#2a2d35;
    --text:#e8eaf0; --muted:#9aa2b1; --accent:#6ea8fe; --warn:#ffb86b;
  }
  * { box-sizing:border-box; }
  body {
    margin:0; padding:2rem 1.25rem 4rem;
    background:var(--bg); color:var(--text);
    font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  }
  header, .item { max-width:1400px; margin:0 auto; }
  header { margin-bottom:2rem; }
  h1 { margin:0 0 .35rem; font-size:1.6rem; letter-spacing:-.01em; }
  .sub { color:var(--muted); font-size:.9rem; }
  .sub code { color:var(--accent); }
  .item {
    margin-bottom:2.5rem; background:var(--card);
    border:1px solid var(--line); border-radius:12px; overflow:hidden;
  }
  .head { padding:.85rem 1rem .6rem; display:flex; flex-wrap:wrap;
          gap:.35rem .75rem; align-items:baseline; }
  .head h2 { margin:0; font-size:1.05rem; }
  .tag { font-size:.75rem; color:var(--muted); border:1px solid var(--line);
         border-radius:999px; padding:.1rem .55rem; }
  .cols { display:grid; grid-template-columns:repeat(3,1fr); }
  @media (max-width:820px) { .cols { grid-template-columns:1fr; } }
  .col { position:relative; }
  .col img { display:block; width:100%; height:auto; }
  .cap { padding:.45rem .75rem; font-size:.78rem; color:var(--muted);
         border-top:1px solid var(--line); }
  .stats { padding:.75rem 1rem; border-top:1px solid var(--line);
           font-size:.82rem; color:var(--muted); }
  .stats b { color:var(--text); font-weight:600; }
  .note { padding:0 1rem 1rem; font-size:.88rem; color:var(--muted); }
  .foot { max-width:1400px; margin:3rem auto 0; font-size:.82rem;
          color:var(--muted); border-top:1px solid var(--line); padding-top:1rem; }
"""


def build(rows: list[dict], out: Path, src_note: str) -> None:
    parts = [_head(src_note)]
    for r in rows:
        gain = (r["sharp_restored"] / r["sharp_severe"]) if r["sharp_severe"] else 0.0
        parts.append(f"""
  <section class="item">
    <div class="head">
      <h2>{r['stem']}</h2>
      <span class="tag">{r['w']}&times;{r['h']}</span>
      <span class="tag">sigma 2.5 &rarr; CodeFormer w=0.7</span>
      <span class="tag">sharpness {gain:.1f}&times;</span>
    </div>
    <div class="cols">
      <div class="col"><img src="{r['rel_clean']}" alt="source">
        <div class="cap">source &mdash; sharpness {r['sharp_clean']:.5f}</div></div>
      <div class="col"><img src="{r['rel_severe']}" alt="degraded">
        <div class="cap">blurred, sigma 2.5 &mdash; {r['sharp_severe']:.5f}</div></div>
      <div class="col"><img src="{r['rel_restored']}" alt="restored">
        <div class="cap">restored &mdash; {r['sharp_restored']:.5f}</div></div>
    </div>
    <div class="stats">
      Sharpness against the blurred panel: <b>{gain:.1f}&times;</b>
      ({r['sharp_severe']:.5f} &rarr; {r['sharp_restored']:.5f}).
      Against the <em>unblurred</em> source, detail reaches only
      <b>{r['truth_ratio'] * 100:.0f}%</b>.
      SSIM to truth <b>{r['ssim_restored']:.3f}</b>, closing
      <b>{r['gap_closed'] * 100:.1f}%</b> of the gap the blur opened.
      Colour drift <b>{r['colour_drift']:.2f}</b> levels.
    </div>
    <div class="note">
      The two ratios disagree on purpose, and the disagreement is the finding.
      The blur destroyed detail; the filter raises the sharpness number without
      putting it back, and the SSIM figure against the real photograph shows
      how little was recovered. Panel&nbsp;2 is the exact image the restorer
      received, so the third panel can be judged rather than taken on trust.
    </div>
  </section>""")
    parts.append("""
  <div class="foot">
    Degradation applied by this pipeline, not found in the source. The
    &ldquo;source&rdquo; column is the real photograph, resized for the web only.
  </div>
</body>
</html>""")
    out.write_text("".join(parts))
    print(f"wrote {out} with {len(rows)} item(s)")


def _head(src_note: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>photolab — severe degradation and restoration</title>
<style>{CSS}</style>
</head>
<body>
  <header>
    <h1>photolab — severe degradation &amp; restoration</h1>
    <p class="sub">
      Real photographs blurred to sigma&nbsp;2.5, then restored with CodeFormer
      at fidelity weight 0.7. {src_note}
    </p>
    <p class="sub">
      Every colour result is checked before publication: a BGR/RGB swap in an
      earlier version of this pipeline passed every sharpness test while
      turning a red t-shirt blue.
    </p>
  </header>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="folder of photos")
    ap.add_argument("--out", default=HERE / "gallery.html", type=Path)
    ap.add_argument("--credit", default="", help="source credit line")
    args = ap.parse_args()

    if not CODE_FORMER_ROOT.exists():
        print(f"CodeFormer not at {CODE_FORMER_ROOT}", file=sys.stderr)
        return 1

    assets = args.out.parent / "gallery"
    assets.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for path in sorted(args.src.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            try:
                row = prepare(path, Path(tmp))
            except RuntimeError as exc:
                print(f"  skip {path.name}: {exc.splitlines()[-1][:90]}", file=sys.stderr)
                continue
            if row is None:
                print(f"  skip {path.name}: no usable face", file=sys.stderr)
                continue
            for key in ("clean", "severe", "restored"):
                dst = assets / f"{row['stem']}.{key}.jpg"
                cv2.imwrite(str(dst), cv2.imread(str(row[key])),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                row[f"rel_{key}"] = f"gallery/{dst.name}"
            rows.append(row)
            print(f"  {row['stem']}: {row['w']}x{row['h']} "
                  f"sharp {row['sharp_severe']:.5f} -> {row['sharp_restored']:.5f}")

    if not rows:
        print("nothing to publish", file=sys.stderr)
        return 1
    build(rows, args.out, args.credit)
    (args.out.parent / "gallery.json").write_text(json.dumps(rows, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
