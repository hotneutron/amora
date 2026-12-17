# Implementation plan: TPU templates for canonical PPP kernels

Status: implemented and locally verified on 2026-12-16; native TPU
qualification not performed. Repository baseline: d4e1bc7.

## Context

The [canonical PPP registry](../benchmark_generators/ppp_canonical/kernels.py)
contains nine kernel IDs and the [materializer](../amora/benchmarking/materialize.py)
produces deterministic case sets. The current [replay contract](../benchmark_generators/ppp_canonical/replay.py)
selects CUDA sources, launch arguments, and NCU settings. Add TPU realizations
of the same canonical cases without changing the case generator, CUDA replay,
or Portable-core V2. This is not a claim of timing comparability or native
qualification.

## Implementation

- Add a package under `benchmark_generators/ppp_canonical/tpu_templates/`.
  Resolve templates by the existing `BenchmarkCase` and canonical shape axes.
  Validate benchmark and kernel revisions, shape keys and dimensions, and
  bound operand/output sizes before allocation. Record a separate TPU
  template revision and source digest. Preserve the original case key and
  manifest digest; do not include TPU sources in the CUDA source fingerprint.
- Implement pure JAX/XLA programs for GEMM, embedding, GELU, RMSNorm and both
  prepass→GEMM variants. Match the canonical formulas, embedding index pattern,
  and FP16 prepass rounding; declare accumulation and storage precision.
  Do not silently substitute BF16. Use nonconstant inputs for validation.
- Implement bounded FlashAttention, FlashMLA and MegaMoE with the sample
  windows and route order from the canonical CUDA fixtures. These are sampled
  workloads, not full operators. Define deterministic handling for unwritten
  outputs and competing stores, with explicit scope labels. The canonical
  MegaMoE inputs are bytes, not native FP8 values.
- Add a manifest-driven inspection and preparation entry point. Reuse the
  canonical manifest loader and verify the case-set digest and selected
  identity. Inspection needs neither NumPy nor JAX. Preparation targets a
  named device, validates dtypes and shapes, and fails explicitly if the
  runtime or device is unavailable. Keep this independent of the CUDA-only
  `classify` and `detail` paths. No simulator, profiler, or corpus changes.

## Verification

- Verify one template per canonical ID. Check manifest identity, tampering,
  shape validation, allocation limits, and no silent device fallback.
- Compare small CPU JAX runs with independent NumPy references for all nine
  templates. Include ragged sample tiles, embedding index wrapping, FP16
  prepass rounding, and the competing-output MegaMoE routes.
- Re-run canonical CUDA materialization tests and verify that an installed
  wheel exposes the TPU template catalog without importing JAX. Where the
  pinned runtime permits, lower small fixtures offline to TPU StableHLO.
  Report CPU correctness, lowering evidence, and native qualification separately.

## Completion evidence

- [Template package](../benchmark_generators/ppp_canonical/tpu_templates/)
  and [operator guide](../docs/development/tpu-ppp-canonical-templates.md)
  cover all nine canonical IDs. CLI inspection and CPU preparation were
  checked against a generated CUDA-target manifest without rewriting it.
- Focused pytest: 33 passed, including all nine CPU semantic comparisons and
  all nine offline TPU7x StableHLO lowerings. Full local CPU suite: 309 passed,
  6 skipped, 2 TPU tests deselected. The installed wheel listed all nine
  templates without NumPy or JAX. All inputs to the CUDA generator's source
  fingerprint matched the baseline, and the resulting fingerprint was
  unchanged.
- Native TPU compilation, execution, and timing were not attempted.

## Request, verbatim

```text
add a TPU template set built against the canonical ppp kernels
```

```text
write an impl plan in .plan/ for review first.
```

```text
Implement the plan.
```

```text
did you persist the plan?
```

```text
commit and push, then create Pull Request to merge tpu branch to main on github
```

```text
rebase our tpu on to github's tpu branch
```

```text
PR #5 merged. Now rebase tpu to current main. then create PR.
```

## Revision History

| Revision | UTC timestamp | Change |
|---|---|---|
| r4 | 2026-12-17T00:51:47Z | Recorded the TPU-only PR scope after PR #5 merged; replayed the local TPU patches on GitHub main without reintroducing the simulator changes. |
| r3 | 2026-12-17T00:08:00Z | Recorded the requested GitHub publication and rebase scope. |
| r2 | 2026-12-16T23:27:36Z | Recorded the nine template realizations, CLI and wheel checks, CPU/oracle and offline TPU7x lowering results, and the unqualified native boundary. |
| r1 | 2026-12-16T23:05:50Z | Persisted the approved implementation plan and the CUDA/TPU verification boundary. |
