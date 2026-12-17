# Plan: TPU microarchitecture probes across generations

**Status:** For review, 2026-12-04. Code baseline: `d4e1bc7`. This plan does not
start implementation, reserve accelerators, or authorize hardware runs.

## Objective and scope

Add a TPU microarchitecture probe suite with two distinct outputs: **validate
published claims at their stated scope** (`PV`) and **infer unpublished
parameters from controlled measurements** (`BB`). Cover all **35 findings IDs**
(18 `PV`, 17 `BB`) and all **13 variants** in the reviewed inventory. Coverage
means every `(finding, exact SKU)` has a disposition and, where applicable,
a path to measurement. It does not mean every physical parameter is observable
or every SKU can be rented. An unavailable target is a documented blocker to
native qualification, not a hardware pass or failure.

Start with placement and a dependency-versus-independent VPU pilot on **one
TPU7x TensorCore**. Port the same protocol to v6e before treating it as reusable
across generations; then add the smaller-array v5e comparison. Develop other SKU readiness in parallel. DMA/HBM, SparseCore, and fabric work
have separate gates; they do not replace or block the first compute pilot. No
model training, simulator coefficient fitting, or portable V2 corpus changes.

## Frozen design inputs

| Input | Contract |
|---|---|
| [TPU findings r3](20261125-1426-findings-tpu-microarchitecture-by-generation.md#parameter-inventory-for-probing) | Source of exact SKUs, parameter IDs and physical claims. SHA-256 `e4e7848b970148cc1bb642948f3b2c2143bc257c0a49c33678d9651841d1e221`. |
| [TPU brainstorm r4](20261125-1341-brainstorm-tpu-microarchitecture-probing.md#method-map-for-the-findings-inventory) | Source of applicable generations, probe/control candidates, evidence limits and the first pilot. SHA-256 `278c5d6ec6a58c9c685d264dedfadad7a116868d3922643ee5ee4d5df45cae2f`. |
| [TPU7x qualification](../reports/google_tpu/tpu7x/qualification-summary.md) and [execution attribution findings](20261123-1437-tpu-findings-execution-join-scalesim.md) | Reusable backend and single-TensorCore observation controls on a specific instance and runtime, not prior measurement of these parameters or a grant of current access. |

Copy the input digests into the implementation coverage manifest. Do not
silently change an ID's scope when the compiler or target changes. Split an
ID into named cases when its claims differ by precision, unit, mode or route.
For example, `PV-MXU-RATE` gets separate chip-peak and exact Ironwood tile cases.

## Target enablement by generation

Each row starts unqualified for this suite. Before first measurement, obtain
approved access; bind provisioned and observed SKU, placement, core mode,
host ownership and exact runtime; run a reference smoke and a minimal witness
for the requested feature. Use the smallest authorized slice that contains
the stated endpoints, not a large slice by default. A requested profile may
supply a label but cannot independently prove the device identity. Multiple
physical modes or runtime locks on the same SKU get separate receipts.

| Exact SKU | First native work or legacy route | Admission boundary and next action |
|---|---|---|
| **v1** | Register the historic source-only contract. If an authorized original ASIC and documented tooling become available, use a separate legacy adapter for weight-tile shift-in, steady partial-sum production, clock and path-width checks. | Not a PJRT/Pallas fallback. Require exact board/driver identity, a correctness witness and matching counters or design evidence. Until then retain the claims and a named access/tooling blocker. |
| **v2** | Seek an exact v2 runtime lock; run placement, JAX vector and BF16→FP32 smoke, then a legal local dependency probe and 128-column/one-MXU compiler contrast. | Feature-test Pallas, trace and local scratch independently. Legacy clock, VLIW, router and SparseCore physical claims need independent evidence; no assumed SparseCore route. |
| **v3** | Repeat v2's comparable cases on a separately locked v3 instance; add the two-MXU contrast only if engine selection is exposed. | Do not inherit v2's timing, runtime or trace join. Separate per-direction ICI evidence from convention-dependent published rates. |
| **v4i** | Add a distinct profile and seek an approved v4i runtime; start with placement, legal compute and exposed memory inventory, then CMEM/OCI and stride fixtures when available. | Do not run these checks on training v4 under a v4i alias. Historical critical-path comparison needs the original baseline or design evidence; public availability is not assumed. |
| **v4** | Establish actual one-core versus Megacore visibility; measure one TensorCore where isolatable; qualify 128-column compute, then CMEM and SparseCore separately. | Whole-Megacore results stay separate. OCS validation needs its own passive configuration evidence; ordinary collective timings do not validate radix or reconfiguration time. |
| **v5e** | Replay the VPU control and matched 128-column BF16 panel on a single-chip target; add the scoped INT8 numerics contrast. | Prefer this for the single-core 128-vs-256 array comparison. Do not assign v5p's core mode, memory budget or SparseCore route. |
| **v5p** | Replay 128-column compute with explicit mode and per-core witnessing; then add SparseCore and ICI panels on separately admitted routes. | Per-TensorCore and Megacore are separate configurations. A published FP8 rate is not evidence of native lowering. |
| **v6e** | First independent port: one TensorCore/chip, rerun placement and VPU contrast, qualify the 256-column MXU and exercise the cross-lane route if attributable. | Requalify timing and profiler schema. Two XLUs is a physical claim, not a count inferred from throughput. A single-chip slice cannot exercise inter-chip ICI. |
| **TPU7x** | First pilot: verify one TensorCore inside the approved instance and replay the prior trace controls. Follow with explicit accumulator panels and, separately, mapped D2D versus adjacent ICI. | Prior lock and topology are starting points only. The exact four-cycle MXU claim needs the published tile, equivalent feed, one attributable MXU and a qualified clock. |
| **8t** | Add a distinct profile using disclosed facts and separately labeled JAX metadata. After access, qualify the visible core map, 16×128 layout candidates, BF16/FP4 routes and SparseCore if exposed. | Do not assume native FP4 or accumulator/ICI details from an import, tentative table entry or comparison with Ironwood. |
| **8i** | Qualify mapped TensorCores and 8×128 layout independently; add on-package reduction only after a CAE-specific witness. Audit Boardfly against an independently sourced active graph. | A generic collective does not identify CAE. Validate the 5× claim only with the matching original baseline and endpoints; otherwise report absolute scoped results if attributable. |
| **8tx** | Register the system distinctly and verify actual runtime identity, visible chip map and allowed instrumentation. Replay legal 8t-derived compute fixtures as new runs; add Boardfly only with its own topology and route evidence. | Same 8t silicon is a reason to try the fixture, not to inherit capabilities, results or system rates. Do not alter security or fabric configuration for measurement. |
| **8i Max** | Verify package/chip/chiplet/logical-device mapping before single-core or package panels. Admit package SRAM/HBM comparisons and any cross-chip or CAE route independently. | Two 8i chips in a package do not imply a particular logical device count, shared address space, CAE route or scaling result. |

For all unqualified rows, record the missing target, lock, mode, capability or
witness and what would reopen it. Legacy or unreleased/inaccessible
configurations can ship as documented coverage, but the native campaign for
that SKU stays open. No substituting a similarly named or later-generation SKU.

## Backend and evidence implementation

- **Discovery and catalog:** Extend the [current profile loader](../amora/backends/tpu/architecture.py)
  and [device discovery](../amora/backends/tpu/capabilities.py). Keep source
  architecture facts, runtime metadata and deployed identity separate. Add
  v1, v4i, 8t, 8i, 8tx and 8i Max catalog records with exact sourced aliases
  only; add no runnable route by declaring a profile. A source-only entry
  must be listable without a runtime alias. Reject alias collisions and
  conflicting requested/observed identity; an uncorroborated override
  cannot qualify a run. Use the [hash-locked bootstrap](../docs/development/tpu-backend.md#reproduce-the-runtime)
  per compatibility row, and record observed wheel/install identity as well
  as version strings.
- **Registry and recipes:** Add a static microarchitecture registry under
  `amora/probes/tpu/microarch/` with family IDs, finding/case mapping, SKU and
  mode applicability, capability predicates, oracle IDs and safe limits.
  Add a separate versioned `microarch` recipe kind to `amora tpu measure`,
  not new semantics for the [existing recipe v1](../amora/backends/tpu/measurement.py).
  `amora tpu list` should distinguish catalogued work from implemented
  families without importing JAX, and dry recipe validation/coverage must
  not open devices. Keep the [nine baseline probes](../amora/probes/tpu/baseline/__init__.py),
  `run --all`, baseline reports and Portable-core V1/V2 unchanged in meaning.
- **Planning manifest:** Materialize a CPU-only coverage matrix (35 IDs ×
  13 SKU keys) with applicable, conditional, or not-applicable rows, reason,
  and case references; expand applicable findings into concrete precision,
  mode and route cases before a campaign. A recipe freezes source and inputs,
  explicit placement, variant/group pairs, work and bytes denominators,
  normalized shape/layout, safe resource ceiling, effect/equivalence margins,
  and held-out points. Axis names distinguish requested from realized counts.
- **Execution:** Reuse the [bounded worker](../amora/backends/tpu/worker.py)
  and [ownership checks](../amora/backends/tpu/ownership.py) for JAX native
  runs, with timeout/release checks and distinct phase receipts. The existing
  [runner](../amora/backends/tpu/runner.py) does not pair/interleave variants;
  add a microarchitecture scheduler that prepares once, verifies the timing
  executable, and pairs samples in a frozen order. Reuse the
  [compiler helper](../amora/backends/tpu/compiler.py) for HLO and extend it
  optionally for Mosaic/layout, allocation or native evidence. JAX service
  flags or an exported primitive are not qualification. Legacy adapters, if
  available, are isolated backends feeding the same evidence contract, not
  exceptions to ownership or correctness.
- **Receipts and reporting:** Reuse [immutable manifests](../amora/backends/tpu/artifacts.py)
  and [layered results](../amora/schemas/results.py). Key receipts by finding,
  subcase, exact SKU, instance/placement, runtime/tool lock and realization.
  Bind the recipe, source, compiler evidence, oracle result, host and trace
  samples, control outcomes, estimates/uncertainty, and hash-verified evidence
  paths. Keep observed units, work denominator and clock domain with every
  measurement. Store applicability, execution/admission state and parameter
  verdict as separate fields: a passed measurement protocol may still leave
  a claim inconclusive or an inference underconstrained. Use stable blocker
  reasons such as `no_target`, `unsupported_runtime`, `no_route`, and
  `insufficient_observability`. Add a separate summary of per-ID outcomes;
  do not weaken the [curated report gate](../amora/backends/tpu/reporting.py)
  to publish incomplete runs as qualified. Keep raw runs under
  `out/tpu/microarch/`; retry only unresolved cases against the same frozen
  comparison or issue a new recipe revision. Never overwrite accepted data.

## Probe packages and acceptance milestones

Each finding has one primary package below. A fixture can supply evidence to
another package without carrying over that package's claim verdict. Follow
the brainstorm's per-ID controls; the milestones here define implementation
order, minimum useful evidence and when to stop.

| Package | Findings IDs | Build, run and close against |
|---|---|---|
| **Inventory and observation** | `PV-PLACEMENT`, `PV-CLOCK`, `PV-ISSUE-FORMAT`, `PV-CAPACITY`, `PV-LEGACY-TIMING` | Device/core sentinels and independent chip inventory; nominal vs runtime-visible/allocatable capacities with bounded touch tests; qualify timing attribution and inspect clocks/decoders only if observable. Keep exact legacy claims as source-only unless matching hardware/baseline evidence exists. Close the initial milestone with a complete CPU catalog and a TPU7x placement/observation receipt, not a native ISA result. |
| **Vector pilot and scalar/cross-lane extension** | `PV-VPU-LAYOUT`, `PV-EXEC-UNITS`, `BB-SPU`, `BB-VPU`, `BB-XLU` | Freeze a single-TensorCore FP32 recipe after preflight: try legal 8×128, eight updates per group, 1/2/4/8 chains, repeats 32/64/128 with 96 held out. Verify each output and RAW/independent work, staging-only and live-loop controls, then reproduce with a changed group size. Close with a scoped slope or an explicit no-identification result, a layout witness and plateau bracket only if resolved. Port to v6e; add scalar and real cross-lane vs no-movement cases only after controls pass. |
| **Matrix execution** | `PV-MXU-GEOMETRY`, `PV-MXU-NUMERICS`, `PV-MXU-RATE`, `PV-MXU-STATE`, `BB-MXU-DEPENDENCY`, `BB-MXU-SERVICE` | Start with runtime-fed BF16 numerical oracles and aligned/tail shape pairs around 128/256. Only after an explicit push/accumulate/pop witness, compare shared and independent accumulator paths, one vs two selected MXUs, fixed RHS, equal useful tile work, and consumer/pop order. Keep distinct precision and packing regimes. Close with separately scoped tile service and dependency observations or bounds; no exact native claim from a padded tile, re-feed/cast chain or unknown clock. |
| **Scheduling and local operand paths** | `PV-LOCAL-PATH`, `BB-MIXED-ISSUE`, `BB-LIVE-STATE`, `BB-LOCAL-ACCESS`, `BB-HANDOFF`, `BB-LOCAL-FABRIC`, `BB-QUEUES`, `BB-SYNC` | Implement matched serial/independent mixed streams, live-set versus chain-count variants, verified scratch loads/stores, operand handoffs, and bounded in-flight/peer synchronization cases. Hold work and layout constant, use disjoint and contender cases, retain traffic and spill witnesses. Close with scoped deltas and contention or capacity brackets. Do not infer bus width, physical FIFO depth, or bank count unless independent observations exclude alternatives. |
| **Local transfer and memory** | `PV-DMA-GRANULE`, `PV-MEM-RATE`, `BB-DMA` | Separate campaign: start from the existing serial Pallas copy/wait control, add directional feed/sink controls, size/alignment/stride and depth, then matched serialized vs double-buffered work. Compare physical byte rates only with attributed traffic; otherwise report requested payload and/or combined route time. No launch when ownership, safe queue limits or completion witnesses are missing. |
| **Sparse and collective engines** | `PV-SPARSE`, `PV-CAE`, `BB-SPARSE`, `BB-CAE` | Use explicit SparseCore subcore placement or independently identified CAE route; verify actual destination visibility and numeric/collision contract. Match placement, payload and work on the dense/non-CAE comparisons. Close with attributed scoped behavior or `no_route`; preserve the separate baseline requirement for the CAE ratio. |
| **Fabric and switches** | `PV-LINK-RATE`, `PV-SWITCH-TOPOLOGY`, `BB-LINK`, `BB-SWITCH` | Freeze explicit endpoint pairs and graph; start with local/same-package/adjacent-chip contrasts on TPU7x. Use reversed and concurrent directions, shared vs disjoint verified routes, and passive topology/OCS evidence where available. Close with endpoint-scoped service or placement sensitivity. Only emit hop increments when endpoints and hops are independently known; never retune hardware topology to force the comparison. |

## Pre → control → results gates

| Gate | Required evidence | Stop or downgrade rule |
|---|---|---|
| **Pre** | Exact SKU/mode and exclusive ownership of all devices the runtime acquires; verified runtime and package lock; frozen case list, IDs, safe buffers/queue sizes, timeouts, sentinels, oracle, and comparable scopes. Establish which ladders are possible: source/metadata, compile/correctness, synchronized host, qualified device spans, or direct counters/native evidence. | Wrong target, uncertain ownership, missing permissions or unsafe resource budget: no device start. Missing ISA, clock, accelerator feature or route: stop only the dependent case and allow an explicitly different realization under its own case identity. |
| **Control** | Golden outputs before and after timing, exact realized dependency/work witnesses, and matched storage, placement, dtype and loop structure. Warm and drain one invocation; interleave pairs in three blocks of at least 30 samples per variant; use the prior 5% relative-MAD starting gate and freeze per-contrast margins before collection. Replay idle/wrong-key/duplicate-join negatives and perturbation checks for a separate trace lane; qualify counter meaning and scope independently. | Invalid outputs, moved work, noise or noncomparable compilation block a parameter claim. On attribution failure keep host program evidence only if those controls pass. No host–device clock subtraction; no device cycles or cross-core spans without an independently qualified domain. Keep generic `device_duration_ns` unset for the prior per-module trace path. |
| **Results** | Verify manifest hashes and counts, same-realization fits (at least three points plus a held out point for timing fits), effect or equivalence interval, and independent replay for admitted numeric claims. Keep expected tolerance and measured uncertainty separate. For `PV`, compare against the cited claim at matching scope; for `BB`, record the result with its work/byte denominator and surviving alternative explanations. | Distinguish `corroborated`, `contradicted` and `inconclusive` from `source_only`/`metadata_only` or `not_evaluated`. For `BB`, keep scoped estimates/bounds distinct from `underconstrained`, `no_route` or failed controls. No peak miss alone is a contradiction; no fitted physical constants from a module span. |

## Delivery and closeout

- **Catalog and harness:** After review, open an execution tracker with each
  package and SKU marked pre/control/results. Require the static 35×13 matrix,
  deterministic recipe freezing, and fail-closed CPU tests before any native
  run. Source-only support on a SKU is an explicit catalog disposition.
- **Pilot and independent port:** Require an immutable TPU7x pilot receipt
  before shipping native microarchitecture results. The go/no-go is whether
  the matched VPU result survives the compiler and timing controls; a negative
  result closes only that pilot contract and does not admit the method.
  Replay the accepted method on v6e, then v5e, with new locks and witnesses.
  Use the two ports to verify the common recipe path does not encode TPU7x
  layout or core-count defaults before broadening generation runs.
- **Remaining SKUs and specialty routes:** Bring up v5p/v4, approved v2/v3/v4i
  configurations, and accessible eighth-generation systems independently;
  keep the legacy v1 tooling search separate. Per-SKU minimum native evidence
  is a passed identity/placement and correctness smoke plus a reproducible
  controlled probe on that SKU (the historical fixture for v1). Record each
  additional applicable case's outcome, not a blanket generation pass.
  Report catalog, exercised, and qualified coverage separately. The
  all-generation *native* milestone remains open for any SKU without its
  minimum native evidence. An accepted blocked or source-only disposition
  closes bookkeeping, not missing hardware coverage.
- **Regression and verification:** Add CPU tests for the 35×13 matrix,
  alias/collision rules, recipe bounds and unsupported branches, oracle and
  pair-control invariants, timestamp/join rejection, reductions, mixed
  outcomes, and missing/tampered manifest artifacts. Test installed-wheel
  listing with TPU imports unavailable. Run the full CPU regression suite
  and opt-in `tpu`, `tpu_pallas`, `tpu_profile` tests on approved targets only;
  existing [native smoke tests](../tests/backends/tpu/test_hardware.py) do
  not by themselves qualify the new suite. Deliver reviewed recipes, the
  per-SKU coverage/qualification index and an operator guide alongside
  implementation. Keep comparative tables limited to matching realized
  work, placement and timing domains.

## Request, verbatim

```text
given the tpu finding and brainstorm doc, write a plan to add TPU micro-arch probes for all the generations.given the tpu finding and brainstorm doc, write a plan to add TPU micro-arch probes for all the generations.
```

## Revision History

| Revision | UTC timestamp | Change |
|---|---|---|
| r1 | 2026-12-05T03:04:38Z | Created the review plan using findings r3, brainstorm r4, and the live TPU integration points. Mapped all findings and inventoried variants to implementation, admission, and results gates without executing a probe. |
