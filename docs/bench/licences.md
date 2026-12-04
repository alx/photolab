# Candidate licences (checked 2026-12-04)

> **DISTRIBUTION CONSTRAINT (operator decision, 2026-12-04): this project is
> non-commercial and will only ever be used non-commercially. Models that
> require non-commercial use are acceptable.**
>
> This removes the commercial blocker from CodeFormer, which was the most
> interesting candidate for the fidelity trade-off. It does not remove the
> *legal* difference: a non-commercial license still imposes conditions, and
> they must be honoured (attribution, notice retention, no commercial
> redistribution). "We are non-commercial" grants permission, it does not
> grant permission to ignore the terms.



Recorded **before** benchmarking, because a licence that disqualifies a model
makes its latency irrelevant. Reading these first saved measuring at least one
candidate that could never ship.

| Model | Code licence | Weights | Verdict |
|---|---|---|---|
| NAFNet | MIT | covered by repo | **usable** |
| Real-ESRGAN | BSD-3-Clause | repo terms | **usable** |
| GFPGAN | Apache-2.0 (except listed third-party parts) | repo | **usable**, check sub-components |
| RVM (RobustVideoMatting) | **GPL-3.0** | repo | **viral** — see below |
| CodeFormer | **S-Lab License 1.0, non-commercial only** | same | **usable here** (project is non-commercial); blocked for any commercial use |
| NVIDIA Maxine | proprietary SDK, NGC account | gated | **account required** |

## The two that change the plan

**CodeFormer is non-commercial, which is now acceptable.** Its licence permits
redistribution and use "for non-commercial purpose" and requires contacting the
authors otherwise. The operator has confirmed this project is non-commercial
only, so CodeFormer is a legitimate candidate rather than a research curiosity.

This matters because it is the most interesting candidate for the fidelity
trade-off: its `fidelity_weight` parameter exposes exactly the
restored-versus-same-person curve this research cares about, and it was
previously excluded on legal grounds rather than measured. It now needs real
benchmarking (org-qfvh.5).

Two conditions still apply, and are easy to lose:
* the copyright notice and licence text must be retained on redistribution;
* commercial use would require contacting the authors first -- so the decision
  table keeps a "commercial use" column even though it is currently moot.

**RVM is GPL-3.0.** For a tool distributed as source this is workable; for
anything linked or shipped into a proprietary product it is not. A
non-commercial project relaxes nothing here -- the GPL is about copyleft, not
fees, so the obligations on redistribution are unchanged and a
source-distributed photolab remains compatible while a linked proprietary
build would not be. This matters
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

Given the non-commercial constraint, **every candidate in this research is now
eligible**: MIT, BSD-3, Apache-2, GPL-3.0 and S-Lab 1.0 all permit
non-commercial use. The decision table therefore keeps a "commercial use"
column that is currently a non-issue, so that a future change of intent
does not require re-running the research to discover what is blocked.

The column that still separates candidates is **copyleft**: GPL-3.0 (RVM)
obliges source distribution of anything combined with it. That is a
distribution question rather than a fee question, and it does not go away
because the project is non-commercial.
