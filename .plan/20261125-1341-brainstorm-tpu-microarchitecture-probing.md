# Brainstorm: TPU microarchitecture probe methods

**Status:** For review. Design only; no new TPU runs, implementation, or model
calibration. Code baseline: `d4e1bc7`.

## What to probe first

Start on **one TPU7x TensorCore with a dependent versus independent VPU
arithmetic probe**. Ask two different questions: how much time does one more
update add to a true dependency chain, and how fast can the same updates run
when several chains are ready? Then test whether the same method can separate
MXU accumulator recurrence from independent matrix-tile service. Report what
we can identify for the verified compiled operation, not a guessed native
instruction latency, issue width, or register-file size.

**Why not DMA first?** The previous draft picked HBM↔VMEM DMA because a working
Pallas fixture made it practical, not because it identifies a compute pipeline
parameter. Sweeping transfer size and queueing would answer a memory-model
question: effective service for a transfer route and how much of it can be
hidden behind compute. The [actual fixture](../amora/backends/tpu/probes.py#L66-L97)
executes copy → wait → compute → copy → wait, so its interval does not even
isolate one DMA direction. For this work, stage fixed-size inputs and outputs
outside the repeated compute body. Use a staging-only control to test for data
movement confounds. Defer the DMA size/depth/overlap campaign.

## What transfers from Hopper and Volta

| Amora CUDA precedent | TPU experiment design |
|---|---|
| The [dependent FFMA loop](../amora/probes/nvidia/baseline/arithmetic_latency/dependent_chain.cu) keeps one value live, feeds it back, and uses `clock64()`. [Independent FFMA chains](../amora/probes/nvidia/baseline/arithmetic_throughput/independent_chains.cu) expose ILP under a different launch. [H100 and V100](../reports/nvidia/SUMMARY.md) have nearly identical dependent results but different independent results in these fixtures. | Vary dependency and available parallel work independently. Keep the same target, tile, work per loop group, and interface across the contrast. Use a slope over in-kernel repeats to separate fixed staging/dispatch from repeated work; we have no equivalent qualified in-kernel timer. |
| CUDA's [dependent WMMA](../amora/probes/nvidia/baseline/tensor_core/mma_latency.cu) feeds back the accumulator; the [throughput fixture](../amora/probes/nvidia/baseline/tensor_core/mma_throughput.cu) uses independent accumulators with several launched warps. Its reported rate is per warp, not whole-device peak. | Test a fixed-shape MXU accumulator recurrence and then independent accumulators on **one TensorCore**. An XLA dot or a Pallas tile is not a native instruction count. A dot followed by a separate VPU add does not identify native MXU accumulator latency. |
| The [mixed-issue probe](../amora/probes/nvidia/baseline/scheduler_policy/mixed_issue.py) compares mixed and single-pipe streams as behavior, not a scheduler identity. The [register-pressure probe](../amora/probes/nvidia/baseline/register_file/register_bank_sweep.py) needs distinct SASS operands even to strengthen a bound. | Compare same-work serial and independent compute streams; use separate component controls. Sweep true live state separately from ILP. Do not transplant CUDA's classification thresholds or infer TPU scheduler count, dual issue, physical register banks, or register capacity from a timing knee. |
| The [Hopper barrier-topology study](trackers/20260902-1142-tracker-gluon-barrier-topology-measurement.md#L271-L291) required matched useful work, non-sync SASS, resource controls, and separate timing and profiling. It distinguished event order from end-to-end speedup. | Compare the deepest available compiler artifacts for the same executable used in both lanes. TPU module attribution is weaker than SASS and PC-level evidence; reject or downgrade a contrast if changed layout, materialization, or lowering can explain it. |

Borrow the controls and the evidentiary bar, not CUDA's warp/SM model, cycle
values, or instruction denominators. Follow Amora's [hardware-first evidence
layers](probing-suite-microarchitecture-plan.md) on each target.

## First pilot: VPU dependency and sustained service

- **Fixture:** One pinned TensorCore, one legal FP32 tile, one Pallas kernel
  program per invocation. Use a bounded, runtime-seeded arithmetic recurrence
  (e.g. `x ← a*x + b` with nontrivial runtime operands). An untimed oracle checks
  every active accumulator for multiple inputs and trip counts. Count a logical
  tile update; call it an FMA only if the claimed realization supports that name.
- **Same-work contrast:** A fixed unrolled group of eight identical-form
  updates, routed into `k = 1, 2, 4, 8` dependency chains. The first case has
  eight consecutive updates of one state; the last case has one update of each
  of eight independent states. Use the same group counts and externally visible
  input/output layout across `k`; keep all active outputs observable. The loop
  changes only the number of groups `R`, preferably a runtime trip count so
  each `k` has one executable. Keep constant the staged bytes, tile layout,
  precision, carried-state interface where possible, and timed dispatch unit.
  Match realized work, not just source shape: extra copies, spills, or changed
  lowering are grounds to split or reject a comparison.
- **Controls:** Stage once before/after the repeated body; verify where the
  staging lands. Compile a staging-only reference and a live loop/control
  reference without the target recurrence. If either collapses, label it as
  such rather than subtracting it. Inspect StableHLO, optimized HLO and the
  deepest available Mosaic IR/dumps for RAW edges, independent accumulators,
  arithmetic form, repeated-work counts, layout, loop form, and memory-space
  traffic. Reject folded/reassociated chains, merged or hoisted independent
  work, and added per-group staging. If native spills are unobservable, do
  not assert a spill-free instruction measurement.
- **Readout:** With `W = 8R` logical tile updates, fit `T(W,k) = a_k + b_k W`
  separately by timing domain. `b_1` is the incremental dependent-chain cost
  for this compiled loop; `1/b_k` is effective tile updates/ns at that chain
  count. These include residual per-group loop cost; claim a resolved
  arithmetic effect only if the controls and a change in group size support
  it. After a meaningful initial gain, bracket the available-ILP saturation
  knee between the last non-plateau point and the first plateau point.
  Require a higher sampled `k` to corroborate the plateau: the interval for
  their slope difference must lie within a frozen equivalence margin. A noisy
  or flat sweep without an initial gain does not establish saturation.

For preflight, try an FP32 `8×128` tile and `R = 32, 64, 128` groups with `96`
held out, if legal and sufficiently above the measured control noise. Adjust
once before freezing if needed; do not select favorable points after sampling.
Use a different unroll/group size as the follow-up witness for any candidate
slope: if the slope moves with scalar loop cadence, report a coupled loop
result. A stable slope alone is not proof that the recurrence stayed on the
intended pipeline.

## Method map for the findings inventory

The [findings IDs](20261125-1426-findings-tpu-microarchitecture-by-generation.md#parameter-inventory-for-probing)
are the contract. `PV` tests a stated claim at its original scope; `BB`
accepts a measured effective quantity, a bound, or an unresolved result.
A `BB` result can constrain a `PV` claim without validating it.

**Applicable generations** gives the claim's SKU scope for `PV` and the
candidate SKU scope for the proposed method for `BB`; neither implies runtime
support, access, or measured qualification. `TC` is shorthand for v2, v3,
v4i, v4, v5e, v5p, v6e, TPU7x, 8t, and 8i. v1 appears only for legacy claims.
8tx and 8i Max are listed separately where relevant; shared silicon or
packaging does not establish the same runtime route or a transferable result.

### Fixture and access rules

- **Placement:** On an exclusive instance, begin with
  `amora tpu inspect-capabilities --device tpu:0`. Compare the [live runtime
  device map](../amora/backends/tpu/capabilities.py#L64-L94) with the provisioned
  slice inventory. Do not pick an intra-chip pair by taking the first two
  devices. Verify explicit device order and endpoint-specific sentinels.
- **Compilation:** Reuse the [compile-before-timing helper](../amora/backends/tpu/compiler.py)
  and [retained-output drain](../amora/backends/tpu/runner.py). The existing
  compiler helper dumps HLO, not native code, and the existing timer does
  not interleave matched variants. Both the realization witness and the
  interleaved harness are work for implementation, not existing capabilities.
- **Low-level matrix access:** The [pinned JAX exports](https://raw.githubusercontent.com/jax-ml/jax/dc4af684446e65ee98eee8090e1ff6f8211473fb/jax/experimental/pallas/tpu.py)
  include `ACC`, `matmul_push_rhs`, `matmul_acc_lhs`, and `matmul_pop`. The
  [primitive contracts](https://raw.githubusercontent.com/jax-ml/jax/dc4af684446e65ee98eee8090e1ff6f8211473fb/jax/_src/pallas/mosaic/primitives.py)
  impose packing and lifetime constraints. Qualify a tiny push/accumulate/pop
  program with dense nonconstant inputs on each target first. Use a matched
  primer: push the RHS, consume its staging register on the first accumulate,
  then reuse the resident RHS with `load_staged_rhs=None` if supported. Pop
  every live accumulator before exit; pop is a potentially blocking read that
  clears the accumulator. A public export is not evidence that a generation
  supports the operation. Do not
  substitute the [baseline dense chain](../amora/backends/tpu/probes.py#L18-L45)
  for native accumulation: it recasts its result to BF16 at every step.
- **Copy and collective access:** Start from the [existing explicit Pallas
  DMA fixture](../amora/backends/tpu/probes.py#L66-L97) for local routes and
  the [core-map guide](https://docs.jax.dev/en/latest/pallas/tpu/core_map.html)
  for remote DMA. Use disjoint, bounded scratch, deterministic peer ordering,
  and the documented send/receive completion rules. Use the
  [SparseCore-specific stream rules](https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html)
  for SparseCore: source-read completion does not certify destination-write
  visibility. Do not intentionally overflow a FIFO, exhaust a device, leave
  an unmatched semaphore, or trigger fabric reconfiguration to measure it.

### Published-claim validation methods

| Findings ID | Applicable generations | Method and comparison | Accept or downgrade |
|---|---|---|---|
| `PV-PLACEMENT` | `TC`; 8tx (runtime map), 8i Max (package); Megacore only v4/v5p, split chiplets TPU7x | Compare `device_kind`, IDs, process, `coords`, `core_on_chip` where present, and addressability with the provisioned chip/host inventory. Run one core-indexed sentinel per named device or TensorCore mesh slot; exchange asymmetric sentinels on an explicitly selected pair. | Corroborate the runtime map if identity, count, and sentinel placement agree. Physical chiplet/package counts need independent inventory at that scope. For Megacore, distinguish two slots on one logical device from two logical devices. No 8i Max claim from JAX count alone. |
| `PV-CLOCK` | v1, v2, v3, v4i (published operating points); TPU7x (example assumption) | Look for documented frequency telemetry or a cycle counter with unit, core/domain and interval scope. Log idle and warmed fixed-work windows. For a counter, compare its delta against a qualified same-device elapsed interval over at least three lengths with independent time semantics (not the same counter re-exported as ns). Repeat under load. Cross-check published nominal and observed operating points separately. | Admit a frequency/cycle conversion only for matching intervals and a reproducible slope; opaque `P State` records, host timestamps, and a quoted 2.2 GHz are not a clock. Otherwise retain nominal frequency as `source_only` and report ns. |
| `PV-ISSUE-FORMAT` | v2, v3, v4i, TPU7x | Inventory available binary/decoder output and any supported register allocation report. If a documented native decode exists for this exact SKU, compile scalar-only, vector-only, matrix-only and mixed fixtures with live operands; inspect decoded bundle boundaries, occupied slot classes and scalar operands. | Only authoritative, independently decoded width/fields or an equivalent hardware witness can check bundle width and slot counts. Current StableHLO/Mosaic and timings cannot; keep those physical claims `source_only` on the current lock rather than fitting a width. |
| `PV-VPU-LAYOUT` | `TC` (dtype and metadata scope vary); conflicting physical/layout claims on TPU7x | For FP32 first, vary sublane and lane extents independently around `8×128`; try the reported `16×256` scope separately. Use identity and one real vector operation on uniquely tagged elements. Pair masks/tails at a fixed padded tile with cases that add a realized tile; repeat for supported BF16 and packed formats without silently changing the operation. | Layout maps, legal shapes, and observed padding/packing can corroborate the software layout. They do not reconcile the two Ironwood physical descriptions without direct evidence for their dtype, lane and register scope. |
| `PV-EXEC-UNITS` | v2 (SPU/VPU), v4 (VPU), v6e (SPU/VPU/XLU), TPU7x (VPU) | Compile scalar, vector and nontrivial cross-lane cases plus matching identity and same-lane controls. Pair them alone and in mixed streams (`BB-MIXED-ISSUE`); if a documented per-unit selector or counter is available, validate its positive/negative response before counting instances. | Establish reachable engines or a concurrency bound only when attributed; verify ALUs/XLUs per lane/core only with independent per-unit evidence. A plateau or empty profiler track is not a count or proof of absence. |
| `PV-MXU-GEOMETRY` | `TC`; 8t/8i have column/count metadata, not confirmed full array geometry | Sweep M, N and K separately around 128 and 256 using legal aligned and tail cases with a fixed reference operand and an explicitly padded equivalent. Record intended and realized layouts, tile counts and conversions. On the low-level route test each legal `mxu_index` separately and the pair with distinct results where available. | A repeatable knee plus layout evidence corroborates a compiler tile boundary. A selector plus attributable activity can corroborate exposed engine instances; neither proves the physical array dimensions or total engine count by itself. |
| `PV-MXU-NUMERICS` | v2/v3/v4i/v4/v5e/v5p/v6e/TPU7x (BF16); v4i/v5e/v6e (INT8); v5p/TPU7x (published FP8 rates); 8t (native FP4 claim), 8i (FP4 peak claim) | Compile BF16→FP32 first; add INT8, FP8 or FP4 only where the exact target admits the format. Compare nonzero dense data, cancellation and range/accumulation witnesses with quantized high-precision references. For rate ratios hold logical MACs and accumulator/output contract fixed and inventory casts, packing, padding and fallback. | Oracle success verifies exposed semantics. Call a path native only with attributable lowering or direct evidence. If work or staging changes, report separate effective rates, not a hardware precision ratio. |
| `PV-MXU-RATE` | `TC` for cited chip peaks; TPU7x only for the exact four-cycle BF16 tile | Extend `BB-MXU-SERVICE` with the exact published BF16 `8×256 @ 256×256` tile, resident RHS and one selected/attributed MXU. Check the packing rule before using this tile: the pinned accumulator interface may require a larger M. Separately compare a chip-level steady-rate case with the claimed precision and chip/core count. | Check the 4-cycle interval only on the actual shape with qualified cycles and equivalent issue/feed scope. Never divide a padded 16-row case to claim 8-row timing. Otherwise give an effective rate or `inconclusive`; falling short of a vendor peak alone is not contradiction. |
| `PV-MXU-STATE` | TPU7x and 8i (JAX metadata); 8t (tentative metadata) | On a supported `ACC` path, allocate groups of disjoint accumulator slices on one named MXU; populate and pop/read back each, including sizes near the documented count if within approved resource limits. Compare the legal allocation boundary and retained lowering with the static field and with `BB-LIVE-STATE`. | Corroborate exposed capacity/behavior, not a physical buffer count absent a direct mapping. A compiler rejection, a spill or 8t's tentative entry is not a measured hardware limit. |
| `PV-LEGACY-TIMING` | v1 (weight shift/result stream), v4i (array critical path) | For v1, seek a matching device and instrumentation with RHS staging separated from the fed-result interval; for v4i, require a reproducible version of the paper's array critical-path baseline or design-level evidence. No runtime equivalent is present in the current TPU7x stack. | Otherwise `source_only`/`not_evaluated`. A TPU7x GEMM or a v4i program latency is not evidence for either historical quantity. |
| `PV-CAPACITY` | `TC`; shared CMEM in v4, per-chiplet HBM in TPU7x, 8i Max for package-level SRAM ratio only | Compare vendor capacity/inventory and runtime allocator stats after an idle preflight. Allocate and touch bounded live HBM regions up to a preapproved cap; use compile-time scratch steps and distinct data for SMEM/VMEM and CMEM only when that space is exposed. Record reservations and per-core/chiplet/chip placement. | Report physical inventory, runtime-visible/usable memory and observed allocatable lower bound separately. Do not force device exhaustion; a rejection gives only the scoped compiler/allocation boundary. |
| `PV-LOCAL-PATH` | v1 (path width), v2 (lane-local VMEM/result FIFO), v4i (OCI groups) | Compare the exact-SKU path diagram/inventory with explicit address-space traffic. If v4i's CMEM/OCI and address-to-group mapping are independently visible, compare same-group versus different-group stream pairs at fixed width, bytes and endpoints; use the same scheme for other documented mappings. | Correct copy and reproducible interference can support reachability/grouping. Physical wire width or a specific FIFO/segment count requires independent design or telemetry evidence; leave unsupported structural claims `source_only`. |
| `PV-DMA-GRANULE` | v4i (512 B native word and 4D DMA), TPU7x (typical TensorCore DMA granule) | Sweep legal payload sizes, offsets and rows/strides around 512 B on the same direction and buffer class. Compare a contiguous request with equal requested bytes and changed stride; for v4i 4D require independently varying source/destination strides and correct data placement. Record legalization/padding and direct transaction evidence if available. | Distinguish legal alignment, effective service quantum and native transaction size. Without a validated traffic witness, do not promote a knee or a compiler constraint to a native beat or wire width. |
| `PV-MEM-RATE` | `TC` for cited chip HBM rates; v4i for CMEM; 8i Max for package HBM bandwidth ratio only | Use separately read-only, write-only and concurrent streams with distinct, observable payloads and a working set that cannot fit in a nearer scratchpad, or explicit copies whose lowering identifies the address space. Keep work per direction and active cores fixed across comparisons. If CMEM is visible on v4i, repeat there; compare HBM at chip scope, not as a TensorCore rate. | Compare against published directional or aggregate rates only with verified traffic, endpoints and scope; otherwise report requested B/s. Concurrent read/write service may be observed without establishing physical ports. |
| `PV-SPARSE` | v2/v3 (physical reference only); v4, v5p, v6e, TPU7x (SKU-specific counts or geometry); 8t (presence) | Use explicit SparseCore subcore meshes; write tagged outputs by core and subcore, and compile legal lane-width/packing contrasts with a dense control. For v4 cross-channel units/SPMEM banks require independent routing/counter information in addition to the reachable operations. | Verify exposed indices/routes, not total physical resources from the mesh API. Do not ascribe TensorCore gather to SparseCore or a stride knee to the documented physical bank count. |
| `PV-LINK-RATE` | v2, v3, v4i, v4, v5e, v5p, v6e, TPU7x, 8t (scope per claim; D2D ratio only TPU7x) | Reuse `BB-LINK`: compare a verified TPU7x same-package D2D pair and adjacent off-chip pair, then direction/bidirectional cases. For per-chip aggregate, exercise a verified set of simultaneous independent links rather than multiplying one pair's throughput. Run 8t versus its stated reference only if both have a matching route and work contract. | Check relative claims only with matched direction, active link count, reference generation and verified rate denominator. Otherwise report per-route effective payload rates; not the physical link spec or its contradiction. |
| `PV-SWITCH-TOPOLOGY` | v2 (on-die router), v4 (Palomar OCS), 8i (Boardfly graph) | Cross-check provisioned adjacency and wrap/route config with explicit endpoint reachability. For Boardfly vs torus, audit shortest-path diameter on the independently sourced same-size active graph. For Palomar radix and reconfiguration time use independent inventory or passive configuration logs of a known transition if available. | Reachability is not adjacency or the actual packet path; calculate hops only for the documented graph. Without fabric visibility the physical radix and switch time remain `source_only`. Never substitute packet latency for optical reconfiguration time. |
| `PV-CAE` | 8i only; matched baseline required for the relative claim | Qualify the `BB-CAE` engine route on 8i. Compare the same collective, payload, participants, placement and synchronization boundary with the vendor's baseline if available, not a different SKU's generic collective. | Admit only an attributed **matched** ratio with uncertainty; if baseline details or route identity are missing, leave the 5× claim inconclusive and publish only the new scoped timing. |

### Black-box inference methods

| Findings ID | Applicable generations | Method and matched control | Report or downgrade |
|---|---|---|---|
| `BB-SPU` | `TC` with a retained scalar/SMEM lowering | Use a scalar SMEM-seeded recurrence (e.g. unsigned `x ← (x+a) xor b` with live operands) in one Pallas program. Compare one and several scalar chains at fixed updates/group; vary group count. Use a staging-only and a live control-only loop. For a branch/control contrast, hold useful arithmetic and traffic fixed and verify the branch or extra loop control actually remains. | Scalar dependency and sustained slopes, plus a separate control increment if isolated. If lowering vectorizes, folds or changes work, report only the realized program behavior. |
| `BB-VPU` | `TC`; TPU7x first, with a legal tile and dtype per target | Use the [VPU pilot](#first-pilot-vpu-dependency-and-sustained-service): one fixed tile, eight updates/group, 1/2/4/8 independent chains, held-out length and a different group size. Compare live-control staging and test layout separately rather than changing both at once. | ns/logical tile update, sustained updates/ns and a bounded ready-chain knee if a corroborated plateau follows a measurable gain. No instruction latency, issue slots or physical lane count. |
| `BB-XLU` | v6e (published XLU anchor); TPU7x and other `TC` targets only with attributable XLU lowering | Use tagged nonconstant vectors to compare a within-lane/layout-only mapping with a genuine cross-lane rotate or transpose and, separately, a reduction. Repeat the movement with a surviving dependency or distinct independent operands; pair the same arithmetic and layout in the no-movement reference. Prevent repeated inverse/canceling permutes from disappearing. | Per-realization slope/interval by movement class and dtype only if the relevant XLU work is attributable. If folded into layout, report no retained operation; if coupled to vector work, report the combined result. |
| `BB-MXU-DEPENDENCY` | TPU7x first; 8t/8i and other `TC` targets only with a supported explicit ACC/pop path | With prepared RHS and fixed legal BF16 tile, compare repeated updates to one `ACC` slice against independently live slices with the same number of updates. Validate every used accumulator. Separately move a fixed amount of independent work from after a pop to before it, keeping the pop and its dependent consumer live. Sweep that lead time in matched pairs; verify both schedules. Compare short and long groups to bound fixed fill/drain plus staging, not fill alone. | Accumulator feedback and result-ready bounds only when those endpoints and ordering survive lowering. An accumulator update need not expose producer-to-consumer latency; a recast/re-feed or pop/store inside the recurrence makes it a combined path. |
| `BB-MXU-SERVICE` | `TC` with a qualified matrix route; per-MXU cases require explicit ACC and engine selection | Hold shape, active core, RHS reuse and logical tile count fixed. Sweep independent accumulators/work groups for one MXU, then partition identical total work over two explicitly selected MXUs where legal. Pop every result; test more than one group length and repeat at an aligned second tile shape. Treat feed/pop overhead as part of the fixture unless separately resolved. | Sustained tile interval or effective MAC/s; attribute concurrent engine use only with per-engine evidence. If feed, lowerings or resource traffic differ, report separate rates instead of an MXU issue interval. |
| `BB-MIXED-ISSUE` | `TC` where both selected streams can be retained and attributed | Begin with scalar–VPU and VPU–MXU. Measure A-only, B-only, ordered A+B and independent interleaved A+B inside one program. Keep both streams, operands, outputs, footprint and loop form fixed; verify ordering and account for any extra dependency bridge or fence. | Compare against the measured ordered case, not two added launch times. If ordering/bridge is not matched or attributable, only a mixed-stream timing effect is identified. |
| `BB-LIVE-STATE` | `TC` for VPU state; MXU state only on targets with an explicit ACC path | Fix the timed operation mix and active chains; sweep extra distinct vector values or ACC slices kept live from before the body to an observable output after it. Use a fixed interface/padded result and retain liveness/allocation/spill artifacts. Vary live-set size separately from ILP. | Give last verified no-spill and first verified spill/changed-allocation point if exposed. Without allocation evidence a knee is pressure-sensitive behavior, not physical register count or a confirmed spill. |
| `BB-LOCAL-ACCESS` | `TC` with verified SMEM or VMEM load/store lowering | Test SMEM scalar dependent indexing and VMEM aligned tile-index feedback separately, keeping data in the named scratch space. Use a fixed-address and a matched address-arithmetic/read-free control. For throughput compare independent disjoint reads, observable stores, and read+write at fixed per-direction counts. | ns/load-plus-feedback or load-to-use only with verified data/memory dependencies; B/s for the realized stores/reads. If the compiler forwards the value or the index path adds unavoidable work, report the scoped composite rather than scratchpad latency. |
| `BB-HANDOFF` | `TC` for attributable endpoint pairs; v6e is an XLU anchor, ACC/pop support is separate | Compare a VPU consumer of a live scalar broadcast with an equivalent pregenerated vector input; compare a VPU consumer of an MXU pop or a retained XLU result with the same consumer of a ready operand. Keep producer and consumer work in both programs, vary only their dependency, and verify memory-space materialization. | An incremental dependency/handoff cost when matched; otherwise a coupled operand-plus-consumer bound. A spill, conversion or changed producer schedule is not a wire delay. |
| `BB-LOCAL-FABRIC` | `TC` for exposed routes; compare v4i CMEM/OCI only when visible | For each exposed route, record alone, paired disjoint buffers, and paired legal phase/stride-offset cases at fixed bytes, layout class and active engines. Sweep offsets independently of stride and look for repeatable slow and fast classes; check an unused offset/stride combination. | Per-route service/interference matrix and a candidate conflict grouping. Require a discriminating mapping witness before naming bank count, port count, or physical datapath width; equal timings often fit multiple fabrics. |
| `BB-QUEUES` | `TC` with a supported route and documented safe in-flight limits | Fix request size, total work and direction. Compare issue/wait depth 1 with larger documented legal depths, e.g. 2/4/8 where supported, using disjoint buffers or ACC slices and matching drain. Run short and long groups; record successful outstanding work only when an issue/completion witness proves it was outstanding. | Bracket the useful in-flight concurrency or give a witnessed lower bound; do not turn a throughput knee into FIFO depth or deliberately enqueue until an error. Skip unsupported result-FIFO routes. |
| `BB-SYNC` | `TC` with regular semaphore and explicit same-core or peer support | Compare a retained regular semaphore signal/wait with an equivalent producer→consumer dependency and same payload/work. Separate same-core order from explicit peer ping-pong, preserve initialization and drain, and use a no-payload case only if legal and meaningful. | Report incremental synchronization or ordered round trip with named participants; if the semaphore is optimized away or data transfer is inseparable, retain only the coupled result. Do not divide a round trip into one-way delays. |
| `BB-DMA` | `TC` with explicit local DMA; CMEM cases only where that space is exposed | **Separate campaign.** Use explicit copy/wait with validated producer and sink in each direction; sweep legal size at depth 1, then a bounded depth sweep at fixed size. Use staging-only, copy-only, compute-only and same-work serialized copy+compute before a disjoint double-buffered case. | Fit direction-specific startup/rate only over a stable same-route range with separable feed/sink. Otherwise report whole route/round trip. Claim overlap only against the matched serialized reference with schedule evidence. |
| `BB-SPARSE` | v4, v5p, v6e, TPU7x, 8t only with an explicit SparseCore route; no established v2/v3 route | On an explicit SparseCore mesh, sweep footprint and indexed order independently: identical index multisets sorted versus shuffled, then vary active subcores or collisions one at a time. Compare the same local gather/scatter/reduction against dense/index-fixed and single-subcore references; verify final written destinations. | Attributed per-realization startup/service and scaling or interference. If only a generic TensorCore route is available that is a different experiment. A push-stream source wait is not evidence that destination writes completed. |
| `BB-CAE` | 8i; 8i Max only after independent CAE and package-route qualification | On a supported 8i lock, start with a verified on-package reduce and fixed participants. Sweep legal payload sizes, compare matched no-op/minimal synchronization and an independently attributed non-CAE path if exposed; compare alone vs a matched TensorCore work panel for interference. | Report startup/service and overlap for confirmed CAE work, not generic XLA collectives. If the runtime cannot select or independently identify CAE, record `no_route` for engine inference; any generic collective curve stays descriptive. |
| `BB-LINK` | `TC` for legal local/off-chip routes; TPU7x for the mapped D2D/ICI comparison | Compare same-chiplet local copy, verified same-package D2D and adjacent off-chip ICI pairs with a single logical flow; repeat reversed, then simultaneous opposite directions. Use equal legal payloads from small to streaming sizes and freeze buffer spaces and completion rule. Confirm returned bytes and both peer waits; use receiver completion plus an explicitly labeled host/module scope. | Fit startup and B/s for the synchronized transfer program by route/direction. Admit endpoint-to-endpoint latency only with qualified source-issued and destination-ready markers in a common clock domain. No automatic local/remote subtraction or half round-trip estimate; multi-core device timing needs its own gate. |
| `BB-SWITCH` | `TC` with route visibility; 8tx only with its own Boardfly map and route evidence | Using a known topology, compare single flows at matched endpoints with different verified routes if available, plus pairs sharing a verified link versus disjoint routes. Match injection, size, direction and endpoint work. Use a distance sweep only within one route class; label any explicit software relay separately from a physical hop. | Report route-level contention and a hop-dependent increment only if actual hops and endpoints are known independently. Without route visibility report placement sensitivity, not per-hop ns, flit width, virtual channels, or arbitration. |

### Proposed execution order after review

- **Now, only for a verified TPU7x allocation:** placement, optional passive
  clock search, compile/layout preflight, and the VPU pilot. Its negative
  result can close off a claim; do not move on just to accumulate timings.
- **After compute controls pass:** scalar and cross-lane probes, then explicit
  matrix probes, mixed execution, local operand paths and live-state limits.
  Read-only claim audits need not wait for the pilot, but never promote a
  metadata cross-check to hardware validation.
- **Separate campaigns:** local DMA/HBM and multi-participant fabric/SparseCore
  work retain their own resource and timing gates. Historical devices, other
  generations, OCS telemetry and 8i CAE work stay unevaluated until the exact
  access and witness exist. They are not fallbacks for a failed VPU probe.

## Pre, control, and results gates

- **Pre:** Freeze the findings ID, exact parameter and comparison, claim scope
  for `PV`, instance/core placement and ownership, runtime/compiler versions,
  flags, source/IR hashes, inputs and oracle, useful work, staging invariants,
  axes, allowed resource use, effect/plateau margins and held-out cases. Record
  a native binary digest only if exported; otherwise record `not_available`
  and use the same compiled executable for timing and profiling. Reuse the
  [native TPU7x qualification](../reports/google_tpu/tpu7x/qualification-summary.md)
  for environment and correctness controls, not timing priors. Require a
  small passing compile-and-correctness witness for any new operation or route
  before timing. If the target or required witness is unavailable, stop that
  row instead of silently substituting a different route or SKU.
- **Control:** Warm resident inputs and drain one invocation per host sample.
  Interleave matched points in three blocks, at least 30 samples per variant
  per block, with the prior 5% relative-MAD gate within and across blocks.
  Check outputs before and after collection. Keep unprofiled host
  dispatch-to-ready and a separate compute/sync trace lane with counters off.
  Re-run the [execution-ID join and sequencer controls](20261123-1437-tpu-findings-execution-join-scalesim.md):
  same-executable replays, idle windows, wrong/duplicate keys, correct core and
  device-local corroboration. Report trace admission by point; do not fit on
  a skewed subset. Only use `profiled_xla_module_span_ns` for corroborated
  modules. The [timestamp check](20261123-1319-tpu-findings-timestamp-normalization.md)
  rules out host–TPU subtraction; those lanes alone do not supply cycles or
  multi-core elapsed time. A [counter](20261123-1246-tpu-findings-profiler-experiment.md)
  needs verified units, scope and attribution, a known-work positive control,
  an inactive/negative control, and a check for instrumentation perturbation.
- **Results:** For repeat or transfer-size fits use at least three fit points
  and a held-out point in the same realized regime. For service by size, fit
  `T = startup + bytes / rate` only where the range supports it; keep size
  knees or changed lowerings separate. Require repeat and held-out agreement;
  an effect interval must clear a frozen practical margin, and a plateau
  needs equivalence inside its frozen band. A `PV` claim is corroborated or
  contradicted only with independent, scope-matched evidence and a comparison
  outside the ambiguity/rounding band for a contradiction. Otherwise record
  `inconclusive`, `metadata_only`, `source_only`, or `not_evaluated`. For `BB`,
  return an effective estimate, bound, `underconstrained`, or `no_route`.
  Host-only effects stay program behavior; an exact physical inference needs
  evidence that rules out competing realizations.

Record one receipt per `(findings ID, case/contrast, target/runtime)` with the
observed units/domain, normalization denominator, paired raw samples or
metadata, compile witness, uncertainty, and acceptance/downgrade reason.
Keep physical claims, normalized observations and optional simulator mapping
separate. Do not fill simulator fields or train from portable V2 labels here.
The first reviewable delivery is placement and VPU layout evidence plus
matched dependency/service slopes, a saturation bracket if supported, and
explicit rejected-row reasons.

## Generation strategy

Pin each result to exact SKU, actual TensorCore/core mode, runtime lock,
realized operation, and timing domain. TPU7x is the first target because we
have an environment and observability baseline, not because its parameters
represent TPU generally. Next, prefer **v6e** to replay the method on a
single-TensorCore chip with the same nominal MXU column granularity in the
[pinned profiles](../docs/vendors/google/tpu/sources.md). **v5e** is the cleaner
smaller-column MXU contrast; use **v5p** separately when core mode can be verified
and Megacore is not mistaken for a single TensorCore. Profile facts nominate
sweep boundaries; they are not measured results. Keep all other SKUs unevaluated.
Compare only like realizations; if runtime or lowering must change with SKU,
label the comparison architecture/runtime-coupled. No coefficient transfers
from another TPU generation, SCALE-Sim, Accorde, H100, or V100.

## Request, verbatim

```text
rebase tpu branch to the head of main. then let's work on the micro-architecture probing of TPUs. start with brainstorming (reuse and doublecheck existing one on TPU if available), persist for review
```

```text
justify "local HBM↔VMEM DMA service and DMA/compute overlap", that's for memory modelling. This is for TPU u-Arch parameter probing, Get inspired how we probe Hopper and Volta, rewrite from scratch.
FYI: I just added AGENTS.md and .agent/rules-rationale.md
Please remove RULES.md
```

```text
update the brainstorm doc with plausible and actionable methods to get/validate the list of entries
```

```text
add one column indicating which generations are applicable for that finding id.
```

## Revision History

| Revision | UTC timestamp | Change |
|---|---|---|
| r4 | 2026-11-26T00:39:07Z | Added one applicability column to both method tables. Distinguished published SKU scope from conditional black-box probe targets, including legacy and eighth-generation variants. Methods and findings IDs are unchanged. |
| r3 | 2026-11-26T00:25:03Z | Mapped all 18 published-claim IDs and 17 black-box IDs to methods, controls and result limits. Cross-checked the pinned matrix API, runtime/compiler helpers and profiling receipts; kept the TPU7x VPU pilot first and set separate gates for DMA, fabric, SparseCore and unavailable physical observations. |
| r2 | 2026-11-25T22:15:19Z | Rewrote from the Hopper/Volta FFMA, WMMA, mixed-issue and register probes, the Hopper barrier study, and TPU compiler/trace receipts. Replaced the DMA-first assumption with VPU dependency/independence as the first parameter contrast; staging remains a control. Added scope, falsifiers, and generation-specific release gates. |
| r1 | 2026-11-25 | Cross-checked the prior TPU backend, native evidence, profiler/latency receipts, and Google/JAX docs; proposed a local DMA/overlap pilot, now superseded. |
