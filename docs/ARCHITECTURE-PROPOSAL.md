# Proposed inference architecture (org-qfvh.7)

A design document, not an implementation. It answers the five questions the
issue asks, each with a number from the benchmarks. Where a number does not
exist yet, it says so rather than filling the gap with a preference.

Status: **steps 1–3 are built** (`photolab.infer.providers`,
`photolab.infer.session`, `StatefulStage` in `pipeline/base.py`); steps 4–5
remain proposals. See
`docs/PROVIDERS.md` and the session notes below.

---

## What the numbers already force

Everything below follows from four measurements taken on the RTX 4070 Laptop
(8188 MiB, CUDA 12.4, onnxruntime-gpu 1.22).

| fact | measurement | source |
|---|---|---|
| RVM matting is real-time | 2.86 ms stateless / **3.60 ms recurrent**, 512×512 CUDA | `docs/bench/rvm-realtime.md` |
| Recurrent costs 26% more, 400 KB state | 3.60 vs 2.86 ms | same |
| Depth is not real-time | **39.4 ms** at 1080p | `docs/BENCH-HARNESS.md` |
| Depth VRAM is input-size driven | **+4516 MiB at 1080p**, +1188 at 720p, +676 at 768² | measured for this doc |
| NAFNet is not viable | 3931 ms, and core-dumps at 256×256 | `docs/bench/realtime-summary.md` |
| TensorRT silently falls back to CPU | 605.9 ms, reported `[CPU]` | `docs/bench/tensorrt-status.md` |

Two consequences that shape the whole design:

1. **Depth is the bottleneck, and it is bound by VRAM and latency together.**
   At 1080p it needs 55% of the card and 2.4× a 60 fps budget. Tiling does not
   fix the latency (it multiplies the work); it only fixes VRAM. So the live
   path cannot run depth at full resolution, and the post-capture path should
   tile rather than raise resolution.
2. **Temporal state is affordable, so the stateless assumption is wrong.**
   Recurrent RVM is 3.60 ms. Designing for stateless frames would trade a
   visible defect (matte flicker) for a saving of 0.74 ms.

---

## Module boundary

Four modules, three of which exist.

```
photolab.infer.providers   ← NEW. one place that decides and verifies providers
photolab.infer.session      ← NEW. model loading, lifetime, VRAM accounting
photolab.infer.tiling       ← NEW. how a large image is cut up
photolab.identity           ← EXISTS. the restorer quality gate
```

plus one extension to existing code:

```
photolab.pipeline.base.Stage      ← add optional `stateful` protocol (below)
photolab.pipeline.stages.matting  ← NEW. wraps an RVM session
```

The rule that keeps this honest: **`photolab.infer.*` knows about models and
tensors; `photolab.pipeline.*` knows about images and stages.** A stage never
constructs an `InferenceSession` itself. Today `OnnxDepthEstimator` does both,
which is why the provider logic had to be written inside it.

### Rejected: a separate video codebase

Rejected. The evidence is that the two paths differ in **scheduling**, not in
transformation: the live path wants 512×512 RVM at 60 Hz, the post-capture
path wants tiled 1080p depth at 1 Hz, but both run the same stages on the same
`ImageBuf`. Two codebases would duplicate the stage library, the presets, and —
most expensively — the provenance rules, whose whole point is that inferred is
never called measured. One runner with two schedulers is less code and keeps a
single place where provenance is written.

---

## 1. Temporal state: a stateful stage protocol

**Decision: extend the `Stage` protocol with an optional stateful variant, and
let the runner carry the state.** Not a session object in `StageContext`, not a
separate video path.

The benchmark decides this in one line: recurrent RVM is 3.60 ms versus
2.86 ms stateless, so state costs **0.74 ms** and buys the removal of matte
flicker. There is no performance argument for statelessness. The question is
only where the state lives.

```python
@runtime_checkable
class StatefulStage(Protocol):
    name: str

    def new_state(self) -> Any: ...

    def apply_stateful(
        self, buf: ImageBuf, state: Any, ctx: StageContext
    ) -> tuple[ImageBuf, Any]: ...
```

The runner keeps `dict[str, Any]` of state keyed by stage name and passes each
stage's own slice back to it. Stateless stages are unaffected — `Pipeline`
checks `isinstance(stage, StatefulStage)` and takes the existing path
otherwise, so all 6 current stages (`bokeh`, `expose`, `localcontrast`,
`passthrough`, `shadowlift`, `tonemap`) and every preset keep working
untouched.

Why not a session object in `StageContext`: `StageContext` is documented as
"everything a stage may need beyond the image itself" and is shared by all
stages. Putting mutable per-stage video state there gives every stage access to
every other stage's state, which is how a stage silently starts depending on
being run after another. Keyed state owned by the runner keeps that
impossible.

Why not a separate video path: see the rejected alternative above.

**Built, with one addition the proposal did not anticipate:** `Pipeline.run`
takes `reset=False`, because continuation is the correct default for video and
reset-by-default would make every frame frame-1 and silently disable the
recurrence. `reset_state()` exists for the boundary between clips, and the
protocol requires `apply_stateful` to return `(image, state)` so a stage that
forgets its state fails loudly at once rather than frames later.

**Cost, stated:** the runner gains a branch, and `Pipeline.run` is no longer
purely functional for stateful stages. The golden-hash test in
`tests/test_pipeline_golden.py` (which exists because "if this changes, either
the pipeline changed or determinism broke") covers image output, not state
threading, so it will not catch a state leak between runs; a test pinning
`reset` semantics has to be written alongside the branch. That is a real loss
of simplicity, accepted because the alternative is flicker that cannot be
tested at all.

---

## 2. Model lifetime and VRAM

**Decision: models are loaded lazily, held for the process lifetime, and the
budget is stated in terms of peak inference VRAM — not loaded weights.**

The per-model figures in `.4` are load-time deltas and they badly understate
the truth. Measured for this doc, cold, one model at a time:

| model | loaded | after first inference |
|---|---|---|
| depth (DA V2 Small, fp16), 512² | +212 MiB | +294 MiB |
| depth, 1080p | +212 MiB | **+4516 MiB** |
| RVM MobileNetV3 stateful, 512² | +178 MiB | +220 MiB |
| depth + RVM + NAFNet all loaded | +1624 MiB | — |

Note on the RVM figure: `.4` reported +58 MiB, which was the *incremental*
delta measured with other sessions already resident. The cold total, measured
above, is 220 MiB. Both are correct; they answer different questions, and
quoting the smaller one as a budget would understate it by 4x.

The gap between 212 and 4516 MiB is ViT activations scaling with token count,
and it is the number that matters.

### The budget against 8188 MiB

| consumer | VRAM | notes |
|---|---|---|
| CUDA context + ORT runtime | ~154 MiB | residual measured after releasing all sessions |
| depth @ 768² (live tile) | 676 MiB | |
| RVM stateful @ 512² | 220 MiB | cold total, measured for this doc |
| **live path total** | **~1050 MiB** | 13% of the card |
| depth @ 1080p (post-capture, untiled) | 4516 MiB | |
| CodeFormer / GFPGAN (not yet measured) | unknown | flagged as a gap |

So **the live path fits comfortably; the post-capture path at full resolution
does not fit alongside anything else.** That single line is the argument for
tiling, and it is also why "how many models coexist in 8 GiB" is the wrong
question — the answer depends almost entirely on input size, not model count.

Lazy load/unload is therefore **needed only for post-capture**, where a
batch run may touch depth, a face restorer, and super-resolution in sequence.
Proposal: an `InferSession` context manager that releases on exit, with the
runner never holding more than one large-vision model at a time in
post-capture mode. The live path holds depth and RVM permanently, because
reloading per frame is obviously absurd and they total about 1 GiB, or 13% of
the card.

**Gap to close before implementing:** CodeFormer and GFPGAN VRAM is unmeasured
(they are `.pth` checkpoints needing a torch load, and `.5` has not run). The
budget above cannot be called complete until it is.

---

## 3. Provider selection: one mechanism, verified per session

**Decision: a single `resolve_providers()` function that returns a verified
record, and a hard failure mode for silent fallback.**

The two traps are well documented: onnxruntime-gpu 1.23+ is built for CUDA 13,
and requesting TensorRT builds a **CPU session** that reports 605.9 ms. In both
cases the dangerous part is the silence.

```python
@dataclass(frozen=True)
class ProviderRecord:
    requested: tuple[str, ...]
    actual: tuple[str, ...]        # from InferenceSession.get_providers()
    fell_back: bool                # requested GPU, actual CPU-only
    cuda_libs_preloaded: int       # count from _preload_packaged_cuda_libs()
    onnxruntime_version: str
```

Three rules:

1. **`get_available_providers()` is never consulted for a decision.** It lies.
   Only the built session's `get_providers()` counts. This is already the
   comment in `depth.py`; this proposes making it structural.
2. **`_preload_packaged_cuda_libs()` moves out of `depth.py` into
   `photolab.infer.providers`.** It is load-bearing and currently private:
   without it every model silently runs on CPU (RVM measured 10.20 ms instead
   of 2.86 ms). A helper that must be called or performance silently degrades
   belongs where it cannot be forgotten.
3. **A provider record is written into every sidecar.** A benchmark number is
   only a GPU number if the session says so, so the record travels with the
   result rather than living in a log line somebody has to trust.

Default policy: request `[CUDA, CPU]` when a CUDA build is present, and **warn
loudly but continue** on fallback for interactive use; **fail** in benchmark
mode, because a benchmark that silently measures the CPU is the bug `.4` spent
a day finding.

**Explicitly rejected: automatic TensorRT.** It is advertised by
`get_available_providers()` and is not installed. A policy that trusts the
advertisement picks a provider that does not exist. TensorRT stays opt-in
behind an explicit flag, and even then the record must show `fell_back`.

---

## 4. Provenance: three words that must not be interchangeable

**Decision: `provenance` is a three-valued field on every sidecar record, and
the values are `measured`, `inferred`, `restored`.**

`measured` — came from the sensor or from arithmetic on it. Tone mapping,
exposure, blur: all measured, because their output is a function of the input
and nothing else.

`inferred` — a model's estimate of something not in the image. Depth is the
case: the map is plausible and is not a measurement. It may be right; it is not
evidence.

`restored` — a model **invented** detail that was never captured. Face
restorers and super-resolution. This is the most dangerous category because the
output looks *better* than the input and contains information the sensor never
recorded.

The distinction that matters is `inferred` versus `restored`: an inferred depth
map describes the scene, whereas a restored face contains *fabricated detail
that a viewer will read as photographic evidence*. Calling both "AI-enhanced"
would erase that difference.

Sidecar field names:

```json
{
  "stages": [
    {"name": "bokeh", "provenance": "inferred",
     "model": "depth_anything_v2_small_fp16.onnx",
     "model_sha256": "...", "providers": {"actual": ["CUDA", "CPU"]}},
    {"name": "restore_face", "provenance": "restored",
     "model": "codeformer.pth", "model_sha256": "...",
     "identity_cosine": 0.94, "identity_threshold": 0.60},
    {"name": "tonemap", "provenance": "measured"}
  ]
}
```

Two rules the implementation must enforce:

* **`provenance` is required, with no default.** A stage that does not declare
  it cannot be registered, so "forgot to label it" fails at startup instead of
  producing a dishonest sidecar.
* **`restored` requires an identity check.** A restorer without an
  accompanying `identity_cosine` is a restorer nobody verified, and `.3`
  exists precisely to make that checkable. The sidecar should be able to
  refuse to claim `restored` without it.

---

## 5. Tiling

**Decision: tile post-capture along a fixed 768×768 grid with 64 px overlap,
and record the grid. Do not tile the live path — reduce resolution instead.**

The measurement that decides this:

| input | depth VRAM | share of 8188 MiB |
|---|---|---|
| 768×768 | 676 MiB | 8% |
| 1280×720 | 1188 MiB | 15% |
| 1920×1080 | **4516 MiB** | **55%** |

VRAM grows super-linearly with token count, so full-resolution 1080p depth
leaves no room for a restorer alongside it. Tiling to 768² drops the largest
single allocation by 6.7×.

Tiling boundary: `photolab.infer.tiling`, which cuts an image into overlapping
tiles and reassembles. It is a **pure function on arrays with no model
knowledge**, so it can be tested against a known answer (tile, reassemble
without a model, expect the original back within the blend error).

Overlap is 64 px rather than 0 because a ViT's attention has no context at a
tile edge, so hard-cut tiles produce seams. 64 px is a proposal, **not yet
measured** — the seam magnitude should be compared at 0/32/64/128 px on a real
photo before this is fixed.

The live path does not tile: tiling multiplies latency, and the live path is
already 2.4× over budget at full resolution. Reducing to 512² or 768² is the
correct live trade, and it is a resolution choice rather than an architectural
one.

**Recorded per output:** `tiling: {"size": 768, "overlap": 64, "grid": [2,3]}`,
or `null`. An untiled 1080p result and a tiled one can otherwise be compared
as though they were the same measurement.

---

## What this proposal deliberately does not do

* **It does not add a scheduler.** Live and post-capture differ by latency
  target; a queue-based abstraction would be larger than the difference and
  hide the one number that matters (ms per frame).
* **It does not unify depth and matting behind one model interface.** Their
  input/output contracts share nothing beyond "takes a tensor, returns a
  tensor". A common base class would be a fiction that grows special cases.
* **It does not resolve which restorer wins.** That is `.5` and `.6`, and it
  needs the sharp reference `.2.2` is blocked on.

## Open questions, with what would answer them

| question | how to answer |
|---|---|
| CodeFormer / GFPGAN VRAM | load and measure, as `.4` did for RVM |
| tile seam magnitude vs overlap | compare 0/32/64/128 px on a real photo |
| is 768² the best live tile | depth latency and VRAM at 512/640/768 |
| recurrent RVM under real motion | needs a video fixture; benchmarks fed zeros |
| does the runner's state branch leak state between runs | implement; the existing golden-hash test would not catch it, so write one |

## Ordering

1. `photolab.infer.providers` — smallest, unblocks everything, and removes an
   existing trap. Do first.
2. `photolab.infer.session` + the sidecar `ProviderRecord`.
3. `StatefulStage` protocol and the runner branch (RVM can then be a stage).
4. `photolab.infer.tiling`.
5. `photolab.pipeline.stages.matting` — the first consumer of 1–3.

Steps 1 and 2 need no model and no new dependency, which is why they came
before anything blocked on the missing reference capture. Both are now built:

### Step 2 as built — `photolab.infer.session`

`ModelSession` / `session()` measure the VRAM *peak* rather than the weight
size, because the measurements showed those differ by 20× for depth (212 MiB
loaded, 4516 MiB at 1080p). `close()` releases the session and the memory is
genuinely returned:

```
peak inside block : +4516 MiB
after release     :  +148 MiB   <- the CUDA context, which is not reclaimable
```

So the context overhead is measured (148–154 MiB depending on run) rather than
assumed, and the module reports it instead of pretending a release is total.

`check_budget()` refuses a load that would exceed the card, because an OOM
halfway through a tiled restore leaves partial output and a confusing
traceback. The measured compound figures make one thing precise that the
proposal only suspected: **depth@1080p + CodeFormer + Real-ESRGAN is 8012 of
8188 MiB.** Three large models at full resolution fit with 176 MiB spare, so
the danger is not the third model — it is the allocation after it.
