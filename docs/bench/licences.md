# Candidate licences (checked 2026-12-04)

Recorded **before** benchmarking, because a licence that disqualifies a model
makes its latency irrelevant. Reading these first saved measuring at least one
candidate that could never ship.

| Model | Code licence | Weights | Verdict |
|---|---|---|---|
| NAFNet | MIT | covered by repo | **usable** |
| Real-ESRGAN | BSD-3-Clause | repo terms | **usable** |
| GFPGAN | Apache-2.0 (except listed third-party parts) | repo | **usable**, check sub-components |
| RVM (RobustVideoMatting) | **GPL-3.0** | repo | **viral** — see below |
| CodeFormer | **S-Lab License 1.0, non-commercial only** | same | **not shippable** commercially |
| NVIDIA Maxine | proprietary SDK, NGC account | gated | **account required** |

## The two that change the plan

**CodeFormer is non-commercial.** Its licence permits redistribution and use
"for non-commercial purpose" and requires contacting the authors otherwise.
It is also the most interesting candidate for the fidelity trade-off, because
its `fidelity_weight` exposes exactly the restored-versus-same-person curve
this research cares about. So it stays in the benchmark as a *research*
reference, but the decision table must mark it non-shippable, and any future
"recommended stack" cannot depend on it.

**RVM is GPL-3.0.** For a tool distributed as source this is workable; for
anything linked or shipped into a proprietary product it is not. This matters
more than usual because RVM is the most plausible real-time candidate and the
one that raises the architecture question (temporal state). If RVM is chosen,
the licence becomes an architectural boundary, not a footnote.

## What was not verified

- **Weights vs code** are often licensed differently. Real-ESRGAN's code is
  BSD-3 but its weights carry separate terms. Code and weights are listed
  separately above where known, but each must be re-read at the version
  actually downloaded.
- **GFPGAN lists third-party components** under other terms inside its
  LICENSE. Not audited here; it needs doing before shipping.
- **Maxine** requires an NGC account and accepts terms interactively, so the
  licence text was not retrieved. It is gated, which is itself the finding.

## Rule for the benchmark

A model may appear in the comparison with any licence. It may only appear in
the final recommendation if its licence permits the intended distribution.
The decision table keeps those two columns separate so a fast model with an
unusable licence is recorded as exactly that, rather than quietly dropped.
