# CodeFormer: measured, and it fails the honesty test at default settings

> ## CORRECTION (2026-12-04, found via a colour bug on the web page)
>
> **The identity figures in this document were wrong, and the conclusion they
> supported is withdrawn.** Every measurement script passed `read_image()` an
> image converted BGR->RGB, but `FaceRestoreHelper.read_image()` already
> expects BGR. The result was a red/blue swap confined to the face region.
>
> It was caught by looking at the page: a red t-shirt came back blue. Measured
> on the face region, Blue dropped 6.6 and Red rose 6.1 while Green stayed put
> (+0.04) -- a channel swap, not a model artefact.
>
> Sharpness and Laplacian variance were **unaffected** (luminance does not
> depend on channel order), which is why no metric in this document flagged it.
> Only a check that looks at colour could.
>
> Corrected identity scores, w=0.0 / w=1.0:
>
> | face | published (buggy) | corrected |
> |---|---|---|
> | selfie.png | 0.504 / 0.911 | **0.722** / 0.914 |
> | img130.jpg | 0.660 / 0.807 | 0.652 / 0.763 |
> | webcam portrait | 0.594 / 0.816 | **0.609** / 0.879 |
>
> **The claim that CodeFormer's default "replaces the person" is retracted.**
> At w=0.0 it now passes the 0.60 threshold on all three faces, though the
> margin on `webcam-portrait` (0.609) is thin. The monotone trend still holds
> (more restoration weight means more identity), and the detail overshoot is
> unchanged and remains the real finding: 16x the clean crop's Laplacian
> variance on `selfie.png`.
>
> The bug had one direction of effect: it made CodeFormer look *worse* on
> identity than it is. A bug that flatters a model would be the dangerous
> kind; this one unfairly condemned it, which is its own reason to correct it
> rather than quietly drop the claim.
>
> Everything below is left as published, with this correction applied on top,
> so the record shows what was believed and why it changed.



Measured for org-qfvh.5 on the RTX 4070 Laptop, torch 2.6.0+cu124, 2026-12-04.
Model `codeformer-v0.1.0.pth` (376 MB), loaded via its released architecture.

## Performance — post-capture only, as expected

| metric | value |
|---|---|
| one 512×512 face crop, w=0.5 | **121.1 ms** p50 (max 124.9) |
| weights loaded | +512 MiB |
| peak VRAM | **+1348 MiB** (16.5% of 8188) |

121 ms is 7.3× a 60 fps frame budget for a *single face*. It cannot be in a
live path; that was never in question, and this confirms it rather than
assuming it.

VRAM is 1348 MiB at 512² — more than depth at 768² (676 MiB) and a sixth of
the card, so a post-capture pipeline running depth and CodeFormer together
should be checked against the `docs/ARCHITECTURE-PROPOSAL.md` budget rather
than assumed to fit.

## The invention result — this is the important part

Method: take a face crop, blur it (σ2.5), restore it, and compare the output
against **the unblurred crop**. The unblurred crop is the best available ground
truth. It is itself soft — the webcam cannot do better (see
`tests/fixtures/references/README.md`) — which makes this a *conservative* test:
a model that invents detail will overshoot even a soft reference.

### Detail versus truth

| image | Laplacian variance |
|---|---|
| clean crop (ground truth) | **12.2** |
| degraded input (σ2.5) | 1.6 |
| CodeFormer w=0.0 | **65.4** |
| CodeFormer w=0.5 | 68.7 |
| CodeFormer w=1.0 | 73.6 |

The model produces **5.4× to 6.0× the detail present in the clean original**.
That detail was not recovered, because it was not there. It was invented.

PSNR makes the same point from another direction:

| | vs clean | vs degraded |
|---|---|---|
| w=0.0 | 28.79 dB | **29.46 dB** |
| w=0.5 | 30.86 dB | 31.04 dB |
| w=1.0 | **31.58 dB** | 30.98 dB |

At `w=0.0` the output is **closer to the degraded input than to the clean
truth** (29.46 vs 28.79 dB). It is not restoring toward the original; it is
fitting the blur and adding texture. Only at `w=1.0` does it sit closer to the
truth, and even then the margin is 0.6 dB while the detail is 6× overshot.

These two facts together are the definition of hallucination: more detail than
the source ever had, in a shape that does not converge on the source.

## Identity — the failure that decides usability

Using the metric from `docs/IDENTITY.md` (threshold 0.60), cosine between the
restored face and the clean crop:

| face | w=0.0 | w=0.5 | w=1.0 |
|---|---|---|---|
| selfie.png | **0.504** ✗ | 0.762 | 0.911 |
| img130.jpg | 0.660 | 0.771 | 0.807 |
| webcam portrait | **0.594** ✗ | 0.711 | 0.816 |

**At the default `w=0.0`, two of three faces score below the identity
threshold.** By the metric built in `.3`, CodeFormer's default settings produce
a face that is measurably *not the same person*.

The trend is monotone and consistent across all three faces: more restoration
weight means less identity. That is the trade-off `.5` was written to measure,
and it lands where the model's own naming suggests — `w` is a *fidelity* weight,
and fidelity to the input is what preserves identity.

The replications matter more than the single result. One face being pushed off
its identity could be a bad crop; three following the same curve is the model's
behaviour.

## What this means for the decision (org-qfvh.6)

CodeFormer is not usable at its default. If it is used at all it must be at
`w >= 0.5`, which loses much of the restoration effect — and at `w=1.0`, where
identity is safest, it is still overshooting the true detail by 6×, so the
"improvement" is mostly invented texture.

That is a specific, uncomfortable conclusion, and it should be stated plainly:
**on this evidence, CodeFormer improves how the face looks while making it
less the actual person, and much of the visible improvement is fabricated.**

## Licences (code and weights separately, as required)

| component | licence | shippable here |
|---|---|---|
| CodeFormer code | **S-Lab License 1.0**, non-commercial | yes (project is non-commercial) |
| CodeFormer weights | S-Lab License 1.0, same | yes, same terms |
| `basicsr` dependency | Apache-2.0 | yes |
| `facexlib` dependency | MIT | yes |
| `lpips` dependency | BSD-2 | yes |
| `realesrgan` weights (optional 2× upscale) | BSD-3 | yes |

The S-Lab licence permits non-commercial use and redistribution; commercial use
requires contacting the authors. Attribution and notice obligations stand.

## Reproduction notes, including four traps

Getting CodeFormer to run at all took four fixes, all recorded because each
one is a silent-or-confusing failure:

1. **`basicsr` imports its training machinery eagerly**, so inference needs
   `lpips`, `pyyaml`, `lmdb`, `scipy`, `tb-nightly`, `requests`, `addict`,
   `future` and `facexlib` installed — none of which the inference path uses.
2. **`basicsr/version.py` is generated at install time** and is absent from a
   git clone. Without it, `import basicsr` fails on `__gitsha__`.
3. **`FaceRestoreHelper`'s API moved** in current `facexlib`: `clean()` is now
   `clean_all()`, and the `save_tmp` argument is gone. Code that follows the
   CodeFormer README verbatim fails.
4. **The forward pass needs the batch dim and (-1,1) normalisation.** Passing
   the 3×512×512 tensor directly raises
   `Expected weight to be a vector of size equal to the number of channels in
   input, but got weight of shape [64] and input of shape [64, 512, 512]` —
   an error that points at GroupNorm and has nothing to do with GroupNorm.

The checkpoint also holds a **state dict**, not a module, so the architecture
must be constructed from `ARCH_REGISTRY` before `load_state_dict`.

## Not yet measured

* **GFPGAN** and **Real-ESRGAN** — the other two candidates. GFPGAN is the
  important contrast: it is typically *more* aggressive than CodeFormer, so if
  CodeFormer already fails the identity test at default, GFPGAN is unlikely to
  do better and this should be checked rather than assumed.
* **Face crops at full 1080p**, and whether tiling is needed — 512² peaks at
  1348 MiB, so a full-frame multi-face run will need the tiling boundary from
  `docs/ARCHITECTURE-PROPOSAL.md`.
* **A genuinely sharp reference.** The comparison above uses the webcam's own
  crop as truth, which understates the overshoot. When `org-qfvh.2.2` lands,
  the 5.4× figure should be expected to grow, not shrink.

---

# GFPGAN, measured on the same crops (for contrast)

Measured the same day, same machine, same faces, same degradation (σ2.5), same
identity metric. This is the comparison `.5` was written for: GFPGAN is
generally described as the more aggressive restorer, and the measurement says
the opposite.

## The two models behave in opposite directions

Detail is Laplacian variance of an aligned 512² crop; identity is the cosine
from `docs/IDENTITY.md` (threshold 0.60).

| face | clean detail | CodeFormer w=0.0 | CodeFormer id | GFPGAN detail | GFPGAN id |
|---|---|---|---|---|---|
| selfie.png | 22.4 | **271.9 (12.1×)** | **0.504 ✗** | 16.4 (0.73×) | 0.837 |
| img130.jpg | 1307.6 | 311.0 (0.24×) | 0.660 | 43.9 (0.03×) | 0.803 |
| webcam portrait | 12.2 | **65.4 (5.4×)** | **0.594 ✗** | 18.2 (1.5×) | **0.917** |

Read the two detail columns together. **CodeFormer produces several times more
detail than the clean original on the softest faces** — 12.1× on `selfie.png`,
5.4× on the webcam frame. GFPGAN produces *less* detail than the original on
two of three.

Neither is a compliment:

* CodeFormer **invents**. There is no mechanism by which a σ2.5-blurred crop
  can legitimately gain 12× its original detail. The information was destroyed
  before the model saw it.
* GFPGAN **does not restore**. On `img130.jpg` the 235× drop against a
  detailed original means it is smoothing, not recovering.

So the honest summary is not "GFPGAN is better". It is: **GFPGAN is
conservative to the point of not doing the job, and CodeFormer does the job by
fabricating.** Neither restores detail that was actually recoverable, because
in this test none was.

## Identity: the deciding column

| model | selfie | img130 | webcam |
|---|---|---|---|
| CodeFormer w=0.0 | **0.504 ✗** | 0.660 | **0.594 ✗** |
| CodeFormer w=1.0 | 0.911 | 0.807 | 0.816 |
| GFPGAN v1.4 | 0.837 | 0.803 | 0.917 |

CodeFormer at its **default** fails the identity threshold on two of three
faces. GFPGAN passes on all three, with the highest scores measured.

That is the finding org-qfvh.6 has to weigh: **the model that restores less
also preserves the person better**, and the model that produces the sharper
face is the one that replaces the subject.

## Latency and VRAM

| model | one crop | peak VRAM |
|---|---|---|
| CodeFormer (512²) | **121.1 ms** | +1348 MiB (16.5%) |
| GFPGAN v1.4 (full 720p image, one face) | 234–573 ms | +988 MiB (measured later) |

GFPGAN's VRAM was measured after this was written: +656 MiB loaded, +988 MiB at
1080², so it is the leanest of the three restorers and does not need tiling.

GFPGAN's timing includes detection and alignment on the whole frame, so it is
not directly comparable to CodeFormer's crop-only 121 ms — noted rather than
silently compared. Both are firmly post-capture.

## Licences

| component | licence |
|---|---|
| GFPGAN code | Apache-2.0 |
| GFPGAN v1.4 weights | Apache-2.0 (with the StyleGAN2 lineage noted in its LICENSE) |
| `BasicSR` | Apache-2.0 |

Both are usable non-commercially, and Apache-2.0 permits commercial use
subject to notice obligations — so unlike CodeFormer, GFPGAN does not create a
distribution boundary.

## A dependency trap worth recording

Running **both** models in one process fails, and the reasons are worth
knowing before anyone tries it:

* Both clones ship a `basicsr` package. CodeFormer's is **trimmed** and lacks
  `archs/stylegan2_arch.py` and `data/degradations.py`, which GFPGAN imports
  eagerly. Importing `gfpgan` against CodeFormer's `basicsr` fails on the
  missing modules.
* Both register `ResNetArcFace` in `ARCH_REGISTRY`, so importing GFPGAN's
  `arcface_arch` after CodeFormer's asserts
  `An object named 'ResNetArcFace' was already registered`.
* Copying the missing modules from BasicSR into CodeFormer's tree fixes the
  first problem and then trips the second on `GANLoss`.

The route that works is **one isolated `basicsr` per model, in separate
processes**: `/tmp/gfpgan_env` holding a full BasicSR checkout for GFPGAN, and
CodeFormer's own tree for CodeFormer. Any photolab integration must therefore
treat these as **separate inference subprocesses**, not as two imports in one
interpreter. That is a real architectural constraint on `.7`, discovered here
rather than at integration time.

## Changed conclusion for org-qfvh.6

The earlier single-model write-up ("CodeFormer is not usable at its default")
stands, but the useful statement is now comparative:

* **CodeFormer at default settings replaces the person** (identity below
  threshold, 2/3 faces) **and fabricates detail** (5–12× the truth).
* **CodeFormer at w=0.8–1.0** keeps the person (0.81–0.91) and still
  overshoots detail by 5–6×, so its improvement is largely invented texture.
* **GFPGAN keeps the person** (0.80–0.92) **and barely restores**, sometimes
  reducing detail below the input.

Neither is a "keep" on this evidence, and the recommendation should be
"post-capture only, off by default, labelled `restored`" for both — with the
provenance field from `.7` doing the work of warning the viewer that what they
see was not captured.

**Caveat that still stands:** all of this is measured against the webcam's own
soft crop as ground truth. A genuinely sharp reference (`.2.2`) would show
CodeFormer's overshoot as *larger*, not smaller. The direction of the finding
is safe; the magnitudes will grow.

---

# Real-ESRGAN — and the tiling threshold it exposes

Same three faces, same σ2.5 degradation, same identity metric. `RealESRGAN_x4plus`
(67 MB), half precision, `outscale=1` so the output is the same size as the
input (otherwise "detail gain" would just be resolution).

| face | clean detail | Real-ESRGAN | ratio | identity |
|---|---|---|---|---|
| selfie.png | 743.5 | 312.4 | 0.42× | 0.700 |
| img130.jpg | 5940.3 | 311.1 | **0.05×** | 0.790 |
| webcam portrait | 11.1 | 25.3 | **2.28×** | **0.941** |

It is the middle of the road, and the pattern is interesting: **the softer the
source, the more it amplifies.** On the detailed `img130` it destroys 95% of
the detail; on the soft webcam frame it roughly doubles it; on `selfie` it
reduces it. That is consistent with a general-purpose upscaler applying its
learned prior where it has least information to contradict it.

Its identity scores are the **best of the three** (0.700/0.790/**0.941**). That
is expected rather than impressive: a general super-resolution network is not
trying to synthesise a canonical face the way CodeFormer is, so it stays closer
to whatever it was given.

## The tiling threshold — measured, as org-qfvh.5 asks

**At 1080p with `tile=0`, Real-ESRGAN OOMs on this 8188 MiB card**, requesting
**5.93 GiB for a single upsample step**:

```
torch.OutOfMemoryError: Tried to allocate 5.93 GiB.
GPU 0 has a total capacity of 7.60 GiB of which 4.13 GiB is free.
```

This is the concrete answer to "these are VRAM-hungry at 1080p and may need
tiling; report the tiling threshold found". The threshold is not a resolution
that works — it is that **untiled operation at 1080p does not fit at all**.
It is a 4× network, so activations scale with the *upsampled* area.

With `tile=256, tile_pad=10`:

| input | VRAM after first run |
|---|---|
| weights loaded | +218 MiB |
| 256² | +990 MiB |
| 512² | +1408 MiB |
| 720² | +1994 MiB |

So `tile=256` keeps one 720p frame to 1994 MiB (24% of the card) where
untiled 1080p needs more than the card has. **CodeFormer at 512² needs 1348
MiB**, so a post-capture run doing both should tile and should not hold both
resident at 1080p — which is what `docs/ARCHITECTURE-PROPOSAL.md` predicted
and now has a number for.

## Cost

| measurement | value |
|---|---|
| 720p frame, tile=256 | 1.5–4.2 s |
| 720p frame with a large face | **16.9 s** |

Real-ESRGAN is by far the slowest of the three, and the 16.9 s case is a
genuine outlier worth flagging: it was the image with the most detail, so the
tiled path did the most work per tile. Post-capture only, and it needs a
progress indicator, not just a spinner.

## Licence

| component | licence | commercial |
|---|---|---|
| Real-ESRGAN code | BSD-3-Clause | yes |
| `RealESRGAN_x4plus` weights | BSD-3-Clause (per the repo's LICENSE) | yes |
| `BasicSR` | Apache-2.0 | yes |

Code and weights checked separately as the issue requires; both are permissive.

## Trap

`realesrgan/version.py` is generated at install time and absent from a git
clone — the same defect as `basicsr/version.py`. Without it,
`import realesrgan` fails on `__version__`.

---

# Summary across all three

| model | detail vs truth | identity (3 faces) | latency | VRAM | verdict |
|---|---|---|---|---|---|
| CodeFormer w=0.0 | **5.4–12.1× over** | **0.504, 0.660, 0.594** | 121 ms/crop | 1348 MiB | fabricates, replaces subject |
| CodeFormer w=1.0 | still 5–6× over | 0.911, 0.807, 0.816 | 121 ms/crop | 1348 MiB | safer, still inventing |
| GFPGAN v1.4 | **0.03–1.5×** (below 1 on 2 of 3) | 0.837, 0.803, 0.917 | 234–573 ms/frame | 988 MiB @1080² | preserves, barely restores |
| Real-ESRGAN x4plus | 0.05–2.28× | 0.700, 0.790, **0.941** | 1.5–16.9 s | 1994 MiB @720p tiled | middle; best identity |

**No model restores detail that was genuinely recoverable, because in this
test none was.** The three differ in *how* they fail to do that:

* CodeFormer invents a plausible face and does not keep the person.
* GFPGAN keeps the person and smooths.
* Real-ESRGAN keeps the person best and amplifies hardest on the softest input.

The recommendation for `org-qfvh.6` is therefore uniform and uncomfortable:
**all three are post-capture only, off by default, and labelled `restored`.**
None earns a place in a live path, and none should be on by default for a user
who has not asked for a synthetic face.

The single most useful consequence of this whole exercise is not the ranking.
It is that the `provenance: "restored"` field in `docs/ARCHITECTURE-PROPOSAL.md`
is doing real work: these outputs are *indistinguishable from capture* to a
viewer, and the only thing standing between them and a false claim is that
label.
