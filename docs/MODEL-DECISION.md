# Decision: what each model is for (org-qfvh.6)

One row per model. Every row cites the latency, VRAM and identity number that
decided it. Licences were settled by the operator's non-commercial constraint
(2026-12-04), recorded in `docs/bench/licences.md`.

The rules, applied literally:

* **live** — fits the per-frame budget alongside existing stages, fits VRAM,
  and preserves identity within the agreed band.
* **post-capture** — otherwise, if the fidelity gain justifies the wait and the
  invention.
* **no** — licence disqualifies it, or its output is indistinguishable from the
  input on our sources.

Budgets: **60 fps = 16.7 ms** for everything. The card is 8188 MiB.

## The table

| model | latency | VRAM peak | identity | verdict | disqualifier / justification |
|---|---|---|---|---|---|
| **RVM MobileNetV3** (stateless) | **2.86 ms** @512 | +58 MiB | n/a (matte) | **live** | 17% of the 60 fps budget. See below for why the recurrent form is preferred. |
| **RVM MobileNetV3** (recurrent) | **3.60 ms** @512 | +220 MiB | n/a (matte) | **live** | 26% more than stateless and removes matte flicker. State is 400 KB. |
| **Depth Anything V2 Small** | 39.4 ms @1080p | **+4516 MiB** @1080p | n/a | **live at reduced res only** | 2.4× the whole 60 fps budget, and 55% of the card, at 1080p. At 768²: 676 MiB. Live only as a downscaled tile; 1080p is post-capture. |
| **NAFNet** (deblurring) | **3931 ms** @512 | not needed | not measured | **no** | 235× the 60 fps budget, **and it core-dumps at 256×256**. A model that segfaults on a valid input shape cannot go behind a camera. |
| **CodeFormer** @ w=0.0 (default) | 121.1 ms/face | +1348 MiB | **0.722, 0.652, 0.609** *(corrected)* | **post-capture, never at default** | Identity *passes* the 0.60 threshold on all three, but `webcam-portrait` is at 0.609 — a thin margin — and the detail is **5.4–16× the clean original's**, which is fabrication. Disqualifier is invention, not identity. |
| **CodeFormer** @ w≥0.8 | 121.1 ms/face | +1348 MiB | 0.914, 0.763, 0.879 *(corrected)* | **post-capture, opt-in** | Safest identity. Still overshoots true detail 5–6×, so the gain is largely invented texture. Only defensible when the user asked for it. |
| **GFPGAN v1.4** | 234–573 ms/frame | **+988 MiB** @1080² | 0.837, 0.803, 0.917 | **post-capture, opt-in** | Preserves identity best among face-specialists and is the cheapest restorer. But it *removes* detail on 2 of 3 faces (0.73× and 0.03× of the original): it smooths, it does not restore. |
| **Real-ESRGAN x4plus** | 1.5–16.9 s/frame | +1994 MiB @720p tiled | 0.700, 0.790, **0.941** | **post-capture, opt-in, tiled** | Best identity of all three, but slowest by 10×, and **untiled 1080p OOMs** (5.93 GiB for one step). Amplifies hardest on the softest source, which is where invention risk is highest. |
| **NVIDIA Maxine** | unmeasured | unmeasured | unmeasured | **unmeasured** | Gated behind an NGC account with interactive terms. Not worked around; see the section below. |
| **TensorRT** | 605.9 ms (CPU!) | +0 MiB | n/a | **no** | Advertised by `get_available_providers()` and not installed. Requesting it silently builds a CPU session. Already 33× slower than CUDA in the measurement. |

## Latency versus the budget, in one line each

```
RVM recurrent      3.60 ms   ################ ..............   fits
GFPGAN           234 ms      ###########################x   post-capture
CodeFormer       121 ms      ###########x................   post-capture
Real-ESRGAN     1500 ms      ############################  post-capture
NAFNet          3931 ms      ############################  no
depth @1080p     39.4 ms     ############x...............   NOT live
```

Depth is the outlier that matters: it is the only *live-stage* candidate that
cannot meet the budget, and the pipeline needs it.

## The awkward outcomes, stated

The issue asks for these explicitly, because a table reading "all good, use
everything" is not a result. This one does not read that way.

**1. The sharpest face is the one that invents most.** CodeFormer produces
5–16× the true detail. Its identity margin at default settings is thin
(0.609 against a 0.60 threshold on one subject), and the detail it adds cannot
have been recovered. It is the model a user would pick by looking at the
output, and most of what they are looking at was not photographed.

> **Correction.** This section originally claimed CodeFormer's default
> "replaces the person" below the identity threshold on two of three faces.
> That was wrong, and caused by a BGR/RGB swap in my own measurement scripts
> rather than by the model. Corrected figures are in
> `docs/bench/codeformer.md`; the retraction and its cause are recorded there
> rather than quietly removed.

**2. The model that keeps the person barely does anything.** GFPGAN preserves
identity (0.80–0.92) and reduces detail below the input on two of three faces.
Its "restoration" is smoothing. Recommended only because it is honest about
doing little.

**3. Nothing restores recoverable detail, because in this test none was.**
All measurements degrade an already-soft webcam crop by σ2.5. There is no
ground truth with detail to recover, so every model is judged on how it
extrapolates — and each extrapolates differently. This is the limitation that
would most change the table, and it is blocked on a phone capture.

**4. A fast model is not usable, and the reason is a crash, not speed.** NAFNet
is MIT-licensed and would have been the leading deblurring candidate. It
segfaults at 256×256.

**5. The most promising vendor option could not be tested.** Maxine is the one
GPU vendor offering built explicitly for this task, and it needs an NGC
account. Unmeasured, not dismissed.

**6. RVM's best form does not fit the current stage interface.** The recurrent
path is recommended (3.60 ms) but needs temporal state that `Stage.apply`
cannot express. `.7` proposes the `StatefulStage` protocol for this; until it
exists, only the stateless 2.86 ms path is implementable, with its flicker.

## The recommended stack

**Live:** RVM (recurrent once `.7` step 3 lands) for matting and background
separation, plus the existing tone stages. **Depth at ≤768², if at all** — the
architecture proposal's tiling boundary.

Live VRAM: **1050 MiB, 13% of the card.** Live latency: **3.60 ms of a 16.7 ms
budget**, leaving 13.1 ms for depth at reduced resolution.

**Post-capture:** depth at full resolution (tiled), then optionally one
restorer. **Not more than one at a time:**

| combination | VRAM | share |
|---|---|---|
| depth @768 + CodeFormer | 2178 MiB | 27% |
| depth @768 + GFPGAN | 1818 MiB | 22% |
| depth @768 + Real-ESRGAN (tiled) | 2824 MiB | 34% |
| **depth @1080p + CodeFormer** | **5864 MiB** | **72%** |

That last row is the reason for the tiling decision: two models at full 1080p
depth fit, but leave 2.3 GiB, so a third would OOM. Tiling depth to 768² brings
the pair to 27%.

**No restorer runs by default.** All three are labelled `provenance:
"restored"` per `docs/ARCHITECTURE-PROPOSAL.md`, because their output is
indistinguishable from capture to a viewer and the label is the only thing
between it and a false claim.

## What could not be measured here, and why

| not measured | why | what would settle it |
|---|---|---|
| NVIDIA Maxine | NGC account, interactive terms; no unattended path | an operator with an account runs the same harness |
| CodeFormer/GFPGAN/Real-ESRGAN against a **sharp** reference | no sharp capture exists; the webcam cannot produce one (`tests/fixtures/references/README.md`) | org-qfvh.2.2, a phone capture |
| Restorer behaviour on *recoverable* detail | as above — σ2.5 on an already-soft crop leaves nothing to recover | same |
| Real-ESRGAN identity at native scale | `outscale=1` chosen so detail gain is not just resolution; the 4× output's identity is unmeasured | a separate run at outscale=4 |
| RVM under real motion | benchmarks fed zeros as state; no video fixture | a short video fixture, then measure matte stability |
| Face restorers on multi-face frames at 1080p | all runs were one face | needs a group photo; VRAM will need the tiling boundary |
| Whether Maxine/restorers hold up on *other* webcams | one device only | second device, same harness |

## What would change this table

Stated so the decisions are revisable rather than final:

1. **A sharp reference.** If CodeFormer's overshoot shrinks against real ground
   truth it deserves reconsideration; the direction of evidence says it will
   grow, but that is a prediction, not a measurement.
2. **Maxine, if it can be tried.** A vendor built for this specific problem.
3. **NAFNet with a working ONNX export and a fixed crash.** Its INT8 graph had
   a malformed `Pad` node as well as the segfault; the upstream `.pth` was
   Google-Drive gated and never tried.
4. **A second webcam.** All identity and detail numbers come from one sensor
   whose softness is already at the first rung of our degradation ladder.
