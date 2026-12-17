# Findings: TPU microarchitecture by generation

**Status:** For review. Public-source inventory as of 2026-11-25. Amora code
baseline `d4e1bc7`. No device runs, new runtime qualifications, or probe-plan
changes. Scope: Google's original inference TPU, the published Cloud TPU
lineage, the documented v4i branch, and eighth-generation disclosures.

## Findings at a glance

- **The execution model is not a larger or smaller GPU.** The published v2
  design has scalar, wide-vector, and matrix execution within each TensorCore,
  with compiler-scheduled work and explicit scratchpads. This is a useful
  starting model for the public programming interface, not proof that later
  chips retain v2's native instruction format or issue rules.
- **Matrix geometry and parallelism changed separately.** Training TPUs went
  from one to two to four 128×128 MXUs **per TensorCore** across v2, v3, and v4.
  v5e and v5p both keep four per TensorCore, but have different TensorCore
  counts per chip. v6e and TPU7x have two larger 256×256 MXUs per TensorCore.
  Original TPU v1 also had a 256×256 array, but for INT8 inference with a
  different data path; it is not precedent for modern BF16 timing.
- **A chip, a chiplet, a TensorCore, and a JAX device are not interchangeable.**
  v4/v5p can expose two TensorCores as one Megacore. Ironwood exposes two JAX
  devices per chip, each a separate TensorCore chiplet with local HBM. TPU 8i
  Max puts two 8i **chips** in one package; do not infer the device map from that.
- **The eighth generation is not one core configuration.** Google disclosed
  8t and 8i in April 2026, then 8tx and 8i Max in November. The pinned JAX source
  describes different TensorCore counts and vector layouts for 8t and 8i. The
  later two systems reuse silicon or change packaging; none is qualified in Amora.

## What is inside a TensorCore?

| Block | Sourced role | What the description does not establish |
|---|---|---|
| **Scalar unit (SPU), SREG, SMEM** | Control flow, address calculation, and scalar data. In the v2 paper, this unit fetches an entire VLIW bundle, executes scalar slots, and forwards work to other units. The paper describes two scalar slots and a 32-entry, 32-bit scalar register file. [P2] | Modern scalar issue slots, branch cost, forwarding latency, or whether a source-level scalar actually remains scalar after lowering. |
| **VPU, VREG, VMEM** | Wide 2D SIMD work for elementwise arithmetic, activation and reduction stages. v2 describes 128 lanes × 8 sublanes and a 32-deep, 32-bit register file per sublane. v6e's Cloud spec and the TPU7x RPA paper independently describe 128 lanes × 8 sublanes; the latter describes a 32-bit `8×128` VREG. VMEM is explicitly managed vector scratchpad, not a transparent cache. [P2, C6, P5, J2] | Per-op issue width or result latency, register ports/banks, spill thresholds, or the physical work implied by a Pallas tile or mask. |
| **Cross-lane units (XLUs)** | Permutes/transposes and related cross-lane data movement; Cloud explicitly lists **two XLUs per v6e TensorCore**. The v2 design paper describes specialized transpose, row-reduction, and column-permutation paths. [P2, C6, J2] | XLU count on other SKUs, fixed cost per arbitrary permutation, or whether a transformation lowers to an XLU, a layout change, or additional instructions. |
| **Matrix multiply units (MXUs)** | Systolic dense multiplication. v2 streams the LHS over a preloaded RHS and returns results through a FIFO; v2 BF16 multiply accumulates in FP32. TPU7x's published RPA mapping also illustrates RHS reuse and sensitivity to contracting/non-contracting dimensions. [P2, P5, C0] | The latency of one dot or accumulator recurrence, the number of native matrix operations in an HLO dot, or how many MXUs a particular executable feeds concurrently. |
| **DMA, scratchpads, sync** | DMA moves data between HBM and local stores. The v2 design describes completion flags; Pallas exposes buffers, pipelines and synchronization objects. Some chips add another store, e.g. **128 MiB of CMEM shared by the two v4 TensorCores**. [P2, P3, J2, J3] | Transfer launch cost, queue depth, VMEM banking, allocated scratch budget, or whether particular compute and transfers overlap. Keep these separate from execution-pipeline parameters. |
| **SparseCore (outside the TensorCore)** | Separate tiled, data-dependent engine for irregular access, embeddings, and operations such as gather/scatter or reductions; its own tiles and scratchpads are not VPU lanes or MXUs. [P3, C0, J4] | That ordinary JAX `gather` uses it, that different generations expose the same programming interface, or that it is native sparse execution within the MXU. |

## Generation inventory through Ironwood

Counts are physical per chip except where indicated. **VMEM / TensorCore** is
nominal JAX metadata, not allocatable scratch space or a measurement [J1].
The same source lists an `8×128` vector layout (sublanes × lanes) for each
TensorCore row below and nominal SMEM of 16 KiB per TensorCore on v2/v3 versus
1 MiB on the listed v4i-through-TPU7x rows. These are not issue rates or
per-program budgets. For conflicting Ironwood register descriptions, see
[the parameter ledger](#published-widths-paths-and-timing). **HBM / chip** is
physical capacity from the cited vendor
sources unless marked otherwise. A dash means not applicable or not
established, as qualified in the row.

| TPU | TensorCores / chip | MXUs / TensorCore | VMEM / TensorCore | HBM / chip | Distinguishing architecture |
|---|---:|---|---:|---:|---|
| **v1** | — | One 256×256 integer array per chip, not a modern TensorCore | — | No HBM; 8 GiB off-chip weight DRAM | PCIe-attached inference ASIC: 8-bit multiply, 32-bit accumulators, weight FIFO and activation unit. The 24 MiB Unified Buffer plus 4 MiB accumulator storage account for the 28 MiB software-managed on-chip memory. [P1] |
| **v2** | 2 | 1 × (128×128) | 16 MiB | 16 GiB | BF16→FP32 training design; scalar/VPU/MXU core, DMA-managed scratchpads, and 2D chip interconnect. The Google survey confirms **2 SparseCores/chip**, not a usable public programming route. [P2, P3, P4, P7, C2] |
| **v3** | 2 | 2 × (128×128) | 16 MiB | 32 GiB | Same basic core organization with twice the v2 MXUs, a 700 → 940 MHz published clock step, larger HBM, and a 2D torus. The v4 paper's comparison reports **2 SparseCores/chip**; that is not Pallas support. [P2, P3, C3] |
| **v4i** | 1 | 4 × (128×128) | 16 MiB | ≈8 GiB [J1] | Inference branch sharing the v4 TensorCore design with a scaled uncore. JAX maps `TPU v4 lite` to `v4i` and lists CMEM; no Megacore. Not an Amora target profile. [P6, J1] |
| **v4** | 2 | 4 × (128×128) | 16 MiB | 32 GiB | Shared 128 MiB CMEM and unified chip HBM, optional Megacore representation, 4 SparseCores/chip. 3D ICI with configurable mesh/torus topology and optical switching at system scale. [P3, C4, J3, J4] |
| **v5e** | 1 | 4 × (128×128) | 128 MiB | 16 GiB | Single-TensorCore variant, 2D torus, Cloud lists BF16 and INT8 peaks. No supported SparseCore route established in the reviewed sources. [C0, C5e, J1] |
| **v5p** | 2 | 4 × (128×128) | 64 MiB | 96 GiB physical; 95 GiB listed usable | Optional Megacore representation; 4 SparseCores/chip, cube-based 3D ICI (small slices without full wraparound). Cloud lists the same FP8 and BF16 peak, not an FP8 speedup or proof of a native instruction. [C0, C5p, J1, J3] |
| **v6e (Trillium)** | 1 | 2 × (256×256) | 128 MiB | 32 GiB physical; 31.25 GiB usable | One VPU (128 lanes × 8 sublanes), two XLUs, one SPU, 2 SparseCores/chip, 2D torus. Cloud lists BF16 and higher INT8 peak, not FP32 vector rate. [C0, C6, J4] |
| **TPU7x (Ironwood)** | 2, one per chiplet | 2 × (256×256) | 64 MiB | 192 GiB, 96 GiB per chiplet | Two chiplets, each with one TensorCore and two physical SparseCores. Dedicated D2D link between chiplets, separate from chip-to-chip ICI. One logical JAX device per chiplet; no v4-style Megacore. Cloud names BF16 and higher FP8 peak. [C0, C7, J1, P5, J5] |

### Cross-checks that matter for Ironwood

- **The 256×256 array is not a dot latency.** The JAX Scaling Book illustrates
  a TPU7x BF16 `8×256 @ 256×256 → 8×256` rate of one tile every four cycles
  **per MXU** under the stated idealized dataflow [J5]. This is a published
  throughput example, not a producer-to-consumer interval, a measured clock
  on our target, or the number of cycles for an arbitrary Pallas dot.
- **Accumulator metadata exists.** The pinned JAX `num_accumulators` is 128
  for TPU7x. Its source defines the field as the count of
  `(num_sublanes, mxu_column_size)`-shaped 32-bit buffers available **per MXU**
  [J1]. This supplies a candidate capacity axis, not the number of independent
  source-level accumulators that will fit, a physical register count, or a
  latency. Older rows setting the field to zero as unavailable must not be
  read as a claim that their matrix engines cannot accumulate.
- **SparseCore naming depends on the view.** Cloud describes four physical
  SparseCores per Ironwood chip and two per chiplet [C7]. Pallas's table
  writes `2 (4 physical cores)` and the pinned JAX row has `num_cores=2` in
  `SparseCoreInfo` [J1, J6]. Do not use the API number as a chip total.
  Similarly, v2/v3/v4 paper disclosures are not negated by missing
  `SparseCoreInfo` in a JAX row. Confirm both physical and runtime scopes.
- **Peak specs are not an instruction inventory.** For example, v5p's Cloud
  FP8 figure and the pinned JAX FP8 rate field (unavailable in that row)
  answer different questions. Retain vendor peaks and compiler fields as
  separate evidence; do not infer native format coverage, sustained rate, or
  bandwidth from either without verifying the realized operation.

## Eighth-generation disclosures

Google's April [C8] and November [C9] descriptions are architecture/packaging
announcements, not Amora runtime evidence. The first two rows also show
compiler metadata present in the exact source already pinned by Amora [J1];
that is evidence of a table entry, not hardware access or runtime admission.
For 8t/8i, **GB** and **MB** below preserve the announcement's labels; **MiB**
uses the exact JAX byte constants for VMEM. The announcement reports **6,528
GB/s** versus **8,601 GB/s** of chip HBM bandwidth and **128 MB** versus
**384 MB** of on-chip SRAM (labeled VMEM), for 8t and 8i respectively [C8].
The 8t's **2× ICI bandwidth** claim is relative to the previous generation;
none of these numbers supplies a physical bus width or a dependent-op time.

| TPU | Core and matrix evidence | Distinguishing blocks, memory and packaging |
|---|---|---|
| **8t** | JAX: 1 TensorCore/chip; 2 MXUs/TensorCore, 256 columns; 16 sublanes × 128 lanes. These are static metadata; the full array geometry was not independently established here. | Google: native FP4, SparseCore and LLM Decoder Engine, VPU/MXU scaling and overlap as design goals, 3D torus; 216 GB HBM. JAX: 128 MiB VMEM/TensorCore; proposed accumulator count is explicitly marked `Need to confirm`. |
| **8i** | Google and JAX: 2 TensorCores/chip. JAX: 2 MXUs/TensorCore, 256 columns; 8 sublanes × 128 lanes. | Google: on-package **Collectives Acceleration Engine (CAE)** in place of Ironwood's four SparseCores; Boardfly rather than torus; 288 GB HBM. JAX: 192 MiB VMEM/TensorCore; a `SparseCoreInfo` row with one core and four subcores. Do not equate that API namespace with four physical embedding SparseCores or assume the CAE mapping from the type name alone. |
| **8tx** | Google says it uses the **same silicon as 8t**. No distinct runtime core map established. | Hardware confidential-computing support; Boardfly topology instead of the 8t training system's torus. No independent VMEM, sustained-throughput, or latency figures admitted here. |
| **8i Max** | Google combines **two 8i chips in one package**. Device/core placement is not established. | Google discloses twice the 8i compute, SRAM and HBM bandwidth per package; those are not per-TensorCore changes. Do not infer the address space, chip-to-chip access cost, or an executable's scaling from the package claim. |

Bare `TPU7` also appears as a JAX identifier with a shared metadata row;
that is not enough to add a separately identified public Ironwood SKU. The
current [Amora catalog](../docs/vendors/google/tpu/sources.md) has seven
profiles (`v2`, `v3`, `v4`, `v5e`, `v5p`, `v6e`, `tpu7x`). Its [native
qualification](../reports/google_tpu/tpu7x/qualification-summary.md) applies to
one mapped TPU7x instance, not every row in this inventory.

## Published widths, paths, and timing

Keep **dependency latency** (result available to a dependent consumer),
**initiation interval** (time between independent starts at saturation),
**dispatch/transfer completion**, and **hop count** separate. Likewise, an
instruction bundle width, a SIMD shape, an access granule, a physical datapath
width, and a sustained payload rate are different fields. In particular,
`512 B per access` does not mean a 4,096-bit bus clocked once per core cycle.

### On-die execution and data movement

| Generation and path | Published parameter | Scope and remaining limits |
|---|---|---|
| **v1 — internal blocks, weight-to-MXU path** | The design paper describes most internal paths as **256 B wide**. The matrix engine double-buffers **64 KiB** weight tiles, takes **256 cycles** to shift in a tile, and produces one 256-element partial sum per cycle in steady state. The upstream weight FIFO holds four tiles. [P1] | The 256 cycles are weight staging, not dependent multiply latency. The partial-sum rate is throughput after filling the pipeline. None is a TensorCore or HBM-bus spec for later chips. |
| **v2/v3 — scalar sequencer → VPU/MXU** | Both use **322-bit VLIW** bundles. The v2 diagram/text specify **2 scalar slots, 4 vector slots** (two for load/store), **2 matrix slots** (push/pop), **1 misc slot** and six immediates. Up to three 32-bit scalar register values accompany the bundle to the VPU. The scalar register file is 32 × 32-bit. [P2, P6] | Encoded slots and forwarded values do not give a wire count or sustainable mixed issue rate. The retrieved description does not give a dependent scalar or vector latency table. |
| **v2 — VMEM ↔ VPU ↔ MXU** | **128 vector lanes × 8 sublanes**, a dual-issue 32-bit ALU and 32-deep register file per sublane in the paper's description. A lane accesses its local slice of VMEM. Matrix push feeds the MXU; a **result FIFO** decouples the MXU from the pop that returns the results to vector memory. [P2, Fig. 3] | These are placement and direction facts. The drawing does not state FIFO depth, bypass timing, VMEM port conflicts, or issue-to-result time. |
| **v4i — local DMA and on-chip interconnect (OCI)** | Distributed **4D, triple-strided DMA** (v2/v3 are 2D, single-strided); independently programmable source/destination strides, **512 B native word**. HBM, CMEM and VMEM are physically partitioned into **four 128 B-wide groups**, with four corresponding OCI segments and **153 GB/s HBM bandwidth per group** (614 GB/s per chip as tabulated, rounded independently). The block diagram separates OCI from the ICI router/link stack, HBM controllers and host interface. [P6, §3 and Fig. 5] | The 128 B partition is a real design detail, not proof of a one-cycle beat, crossbar dimensions or arbitration policy. The paper says v4i and training v4 share a TensorCore design with **scaled** uncores, so this exact partitioning is not automatically a v4/v5/TPU7x spec. |
| **v4i — CMEM and MXU** | CMEM roofline inputs: **2,000 GB/s read**, **1,000 GB/s write**, with simultaneous read/write capability. VLIW is about **25% wider** than v3. The MXU sums products in groups of four rather than a chain of 128 two-input adds; authors report **one-quarter of the baseline array critical-path latency**. [P6, §§3, 5] | Directional CMEM rates are not memory load-to-use latency. The MXU ratio is against the paper's summation baseline, not an absolute cycle count or measured fourfold speedup of a dependent GEMM. |
| **v4 — dense VPU and SparseCore cross-channel paths** | Dense TensorCore VPU: **128 lanes, 16 ALUs/lane**. Each SparseCore has **16 tiles**, an **8-wide SIMD** unit per tile and **16 banks** of a **2.5 MiB** SparseCore vector scratchpad. Five units operate across these banks: DMA, sort, sparse reduce, fork, and concat. [P3, Figs. 2, 7] | The SparseCore bank count is **not** the dense TensorCore VMEM bank count. The cross-channel units have data-dependent runtimes; the paper does not publish the physical switch or its arbitration latency. |
| **v6e — VPU/XLU** | **128 lanes × 8 sublanes**; **two XLUs per TensorCore**. [C6] | No per-XLU port map, permute initiation interval, or cross-lane dependency latency established. |
| **TPU7x — vector and matrix paths** | RPA and pinned JAX use **8×128** for the FP32 vector layout; RPA describes a typical TensorCore DMA granule of **512 B** (128 × 32-bit). The Google architecture survey separately reports a **16×256** Ironwood vector register, four general-purpose ALUs per lane in its terminology, and VLIW instructions **more than 50% wider** than v2. The Scaling Book gives a **4-cycle steady-state BF16 tile interval per MXU** for its `8×256 @ 256×256` example. [P5, P7, J1, J5] | The sources do not reconcile the two register descriptions or their lane/packing scopes; use the verified software layout to design cases, not either figure as the definitive physical issue width. The four cycles are not recurrence latency. No physical OCI width, FIFO depths, or VMEM bank map established for Ironwood. |
| **8t / 8i — vector width and on-package reduction** | JAX lists **16×128** and **8×128** vector layouts respectively, as metadata. For 8i, Google describes the **CAE** on a chiplet, and claims **5× lower on-chip collective latency**; no absolute time is given for that comparison. [J1, C8] | These are not complete native width/latency specifications. No 8i CAE port/routing/buffer spec or 8t dependency/issue table established. Do not inherit results for 8tx or 8i Max from this row. |

### Dedicated links, routers, and switches

| Scope | Published parameter | What not to infer |
|---|---|---|
| **v2 on-die ICI router and v2/v3 ICI** | v2 has **two on-chip links and four off-chip links** to the router; the authors describe the internal links as roughly twice as fast and remote DMA as push-only. The later survey lists **4 × 62 GB/s** for v2 and **4 × 70 GB/s** for v3, per direction per chip. The v4i paper instead lists v3 at **4 × 656 Gb/s** without establishing an equivalent payload-rate convention. [P2, P6, P7] | Keep source conventions separate. These are connectivity/link-rate disclosures, not on-die router flit width, virtual-channel counts, or single-hop delay. |
| **v4i, v4, v5e/p, v6e, TPU7x chip-to-chip** | v4i paper: **2 × 400 Gb/s** per chip as tabulated. Training v4: **6 × 50 GB/s** per direction; v5p and TPU7x: **6 × 100 GB/s** per direction (consistent with **1,200 GB/s** bidirectional aggregate per chip). v5e and v6e Cloud specs give **4 ICI ports/chip** and **400** and **800 GB/s** bidirectional aggregate, respectively. [P6, P7, C5e, C5p, C6, C7] | Do not interpret per-chip totals as single-link rates or infer each port's rate from an aggregate. None measures effective collective bandwidth or discloses on-die port widths. |
| **TPU7x package — D2D vs ICI** | One dedicated route between the two TensorCore chiplets; Google describes D2D as **6× faster than a 1D ICI link**. Each chiplet has dedicated HBM. [C7] | Not 6× the chip-wide ICI aggregate. The comparison does not specify a D2D physical lane width, packet round-trip time, or arbitrary remote load latency. |
| **v4 pod — Palomar optical circuit switch** | **136×136** (128 ports plus 8 spares), 3D MEMS mirrors reconfigure on a **millisecond** timescale; **96 optical links** leave each `4×4×4` chip cube and connect to **48 OCSes** in the described topology. ICI routing itself is distributed on the TPU chips; OCS establishes optical paths below ICI. [P3, P7] | Reconfiguration time is not per-packet latency, and the 136 ports describe a rack-scale optical switch, not the TPU's on-die switch. Do not assume later generations use the same OCS radix. |
| **8i pod — Boardfly** | Fully connected **4-chip** tray with **12 external links**; **8 boards/group**, with four of each board's external links toward OCS. Google shows **7 maximum ICI hops** vs **16** on its 1,024-chip torus comparison. [C8] | Hops are not time. The routing graph says nothing about per-hop processing, queueing, or collective startup latency. |

### What a timing number can establish

The reviewed sources do not provide a native per-op dependency-latency table
for contemporary SPU, VPU, XLU, or MXU operations. The public TPU latency
studies use different scopes: SCALE-Sim TPU fits kernel/fusion timing and an
effective cycle-to-time model [P8]; Google's microbenchmarks record GEMM
throughput and collective completion time [C10]. Neither yields native
pipeline latency, the width of a hidden bus, or a router hop time. An
inferred `GB/s ÷ clock` is at most **effective bytes per cycle** for that
realization, not a physical width without independently known clock domain,
transfer protocol, utilization, and concurrency.

## Parameter inventory for probing

The work has two distinct jobs: **validate a stated claim** at its original
scope, and **infer a parameter that was not published**. A claim is a target
for validation, not a constant to assume in the inference. The IDs below
are the handoff to the [brainstorm](20261125-1341-brainstorm-tpu-microarchitecture-probing.md).
This revision lists the parameters and what would count as a result; it does
not select probe methods or record new measurements.

### Published claims to validate

For each check, retain the cited claim, the independently observable quantity,
and whether they share a scope. Reading back the same JAX static table confirms
metadata exposure, not the underlying hardware. Missing a vendor peak is not
by itself a contradiction: the scope, realized instructions, clock, and feed
conditions may differ. Do not report measured behavior as confirmation of a
physical claim if several hardware realizations could produce the same result.

| ID | Parameter and claim | Validation target and scope |
|---|---|---|
| `PV-PLACEMENT` | TensorCores/chip, chiplets/package, logical devices and core modes. v4/v5p Megacore; TPU7x split chiplets; 8i Max two chips/package. [C4, C5p, C7, C9, J1, J3] | Distinguish physical counts, addressable cores, and the runtime device-to-core/chip map. Verify whether the claimed mode is exposed on the actual instance. |
| `PV-CLOCK` | Published operating points, e.g. v2 700 MHz, v3 940 MHz, v4i 1.05 GHz, and the 2.2 GHz assumption in the Ironwood throughput example. [P2, P6, J5] | Keep nominal frequency, observed frequency under load, and timestamp domain separate. Check which clock the number applies to; no conversion from elapsed ns to cycles without a qualified clock for that interval. |
| `PV-ISSUE-FORMAT` | VLIW bundle widths and slots: 322 bits on v2/v3, v4i about 25% wider, Ironwood more than 50% wider than v2; v2 scalar slots and SREG organization as described above. [P2, P6, P7] | Check native encoding, admissible slot classes, and SREG organization only to the extent visible. A sustained operation rate is not a bundle width or a slot count. |
| `PV-VPU-LAYOUT` | Vector shape and packing (sublanes × lanes for layout): v6e `8×128`; Ironwood `8×128` FP32 layout vs `16×256` survey description; 8t `16×128` and 8i `8×128` JAX metadata. [C6, P5, P7, J1, J2] | Check the layout for each dtype and distinguish software-visible tile, physical grouping, and packing. Treat the two Ironwood descriptions as separate claims until their scopes can be reconciled. |
| `PV-EXEC-UNITS` | Published SPU/VPU organization, ALU count or issue capability, and XLU count; e.g. v4's 16 ALUs per lane, the Ironwood survey's ALUs per lane, and two XLUs per v6e TensorCore. [P2, P3, P7, C6] | Keep physical unit count, effective width, and legal simultaneous work separate. Do not infer counts or equate different sources' lane terms from the throughput of one operation. |
| `PV-MXU-GEOMETRY` | MXUs/TensorCore and array dimensions, including 128×128 through the v5 variants and 256×256 BF16 on v6e/TPU7x. [P2, P3, P7, C0, C6, J1] | Verify active engine scope and effective tile boundaries by operand precision. A timing/padding knee can support tiling behavior but cannot alone verify the array or engine count. |
| `PV-MXU-NUMERICS` | Advertised input and accumulation formats and rate ratios, e.g. BF16→FP32, v6e INT8, Ironwood FP8, and 8t native FP4. [P2, C0, C6, C7, C8] | Record the input, accumulator and output types, conversions or packing, and whether a native path is established. Compare like work before attributing a rate difference to a precision path. |
| `PV-MXU-RATE` | Ironwood's BF16 `8×256 @ 256×256` example at **4 cycles/tile/MXU** and chip-level peak rates. [J5, C7, C8] | Check the specified steady-state interval or bound for that tile and, separately, peak compatibility for the claimed chip scope and dtype. Neither quantity is a dependent result latency. |
| `PV-MXU-STATE` | JAX accumulator metadata: 128 32-bit `(num_sublanes, mxu_column_size)` buffers per Ironwood MXU; 8t entry marked unconfirmed. [J1] | Check configuration/exposure and the stated scope. Do not equate practical live-accumulator capacity with physical buffers, or treat a tentative entry as a verified claim. |
| `PV-LEGACY-TIMING` | v1 256-cycle shift-in of a 64 KiB weight tile and one partial-sum vector/cycle once fed; v4i one-quarter baseline array critical path. [P1, P6] | Validate only at the historical route and stated baseline. If the baseline or target is not reproducible, retain the reference without substituting an end-to-end GEMM time. |
| `PV-CAPACITY` | Nominal SMEM/VMEM/CMEM, physical/usable HBM and memory sharing, including shared v4 CMEM, TPU7x HBM per chiplet, and 8t/8i reported chip SRAM. [P3, C5p, C6, C7, C8, J1] | Report separately in bytes for each per-core, chiplet, or chip scope: physical capacity, runtime reservation, and allocatable capacity. A program allocation failure does not measure physical capacity. |
| `PV-LOCAL-PATH` | Published on-die path geometry: v1's typical 256 B paths; v2 lane-local VMEM and MXU result FIFO; v4i four 128 B memory groups/OCI segments. [P1, P2, P6] | Check endpoint connectivity, grouping and physical width as separate claims. Confirmation of a visible transfer granule or a shared bottleneck is not confirmation of wire count. Do not inherit v4i's uncore on training v4. |
| `PV-DMA-GRANULE` | Access granule and stride features: v4i 512 B native word and 4D DMA; TPU7x typical 512 B TensorCore granule. [P5, P6] | Check legal and effective granules, stride dimensions and the named endpoints. Do not equate requested alignment, a native transaction, and bytes per bus cycle. |
| `PV-MEM-RATE` | Published memory rates: v4i CMEM 2,000 GB/s read, 1,000 GB/s write with simultaneous access; per-chip HBM rates for each SKU. [P6, P7, C5e, C5p, C6, C7, C8] | Record separately read, write, concurrent and aggregate scope. Compare physical traffic only where directly attributable; requested payload rate is not physical traffic. |
| `PV-SPARSE` | SparseCore count/exposure, tiles, SIMD width and v4 cross-channel units/SPMEM banks. [P3, P7, C7, J4, J6] | Distinguish per-chip physical count from per-logical-device exposure and per-SparseCore topology. A generic gather or sparse operator does not establish that route. |
| `PV-LINK-RATE` | ICI link/port counts and rates, the TPU7x D2D-to-1D-ICI claim, and the 8t ICI increase. [P2, P6, P7, C5e, C6, C7, C8] | Compare like link counts, traffic directions, endpoints and reference generations. A bidirectional chip total and a per-link payload rate are not interchangeable. |
| `PV-SWITCH-TOPOLOGY` | v2 on-die router connectivity; v4 Palomar OCS radix and reconfiguration timescale; 8i Boardfly hierarchy and stated 7-vs-16-hop comparison. [P2, P3, P7, C8] | Check visible adjacency, route/hop scope and switch configuration separately. Optical reconfiguration time is not packet traversal time. No inference of on-die radix from the pod graph. |
| `PV-CAE` | 8i CAE presence and Google's relative reduction in on-chip collective latency. [C8] | Check engine attribution separately from the **5×** latency claim. That claim needs the original endpoints, participants, collective and baseline; without them, report a new scoped result, not a validation of the ratio. |

### Unpublished parameters to infer by black-box probing

For these rows the useful deliverable is a value, an interval, or a set of
indistinguishable hypotheses. Name the realized operation or route, not just
its source spelling. If the observation is only a module or a collective
interval, an inferred parameter must remain conditional on that scope.

| ID | Parameter to infer | Reportable quantity and limit |
|---|---|---|
| `BB-SPU` | Scalar arithmetic dependency and independent service; branch/loop control cost. | Time per dependent scalar update, reciprocal sustained rate and control cost by operation/type. Do not label a vectorized operation as scalar. |
| `BB-VPU` | Vector dependency cost, independent service, and ready-chain saturation. | ns per compiled tile update, sustained tile rate and effective chain-count interval at the knee. Record useful elements, realized layout/packing and tails; the knee is not native issue width. |
| `BB-XLU` | Cross-lane permute, transpose and reduction costs. | Dependency cost and independent rate by realized operation, movement scope and dtype; separate zero-work layout changes and multi-unit lowering. Do not assign a VPU+XLU composite to one unit. |
| `BB-MXU-DEPENDENCY` | Matrix fill/drain, accumulator recurrence, and result-ready delay. | Distinguish operand acceptance, accumulator feedback and consumer visibility where the timing can resolve them. Otherwise report a combined dependency bound for the realized tile; do not equate it to the steady-state interval. |
| `BB-MXU-SERVICE` | Sustained matrix service and effective concurrent MXU use. | Tile interval, effective tile/s or logical MAC/s by shape, precision and active TensorCore; distinguish onset of saturation from evidence of how many engines were active. |
| `BB-MIXED-ISSUE` | Pairwise progress and contention among scalar, vector, cross-lane and matrix pipelines. | Supported overlap or slowdown envelope for a verified pair of streams. Do not infer specific issue slots or arbitration from one aggregate overlap ratio. |
| `BB-LIVE-STATE` | Usable vector and matrix accumulator state, and spill/pressure thresholds. | Range in simultaneously live values or tile bytes before a realized spill or other cost change. A threshold is not a physical register or accumulator count. |
| `BB-LOCAL-ACCESS` | SMEM→SREG and VMEM→VREG load-to-use, store service, and simultaneous read/write service. | Per-route dependent latency and effective transfer rate by access width and direction; keep register bypass, contention and spilled traffic separate where identifiable. |
| `BB-HANDOFF` | SPU→VPU operand/control forwarding and VPU↔MXU or VPU↔XLU operand/result handoff. | Incremental producer-to-consumer cost, effective service and in-flight limits per path. If endpoint execution cannot be separated, report a coupled handoff bound. |
| `BB-LOCAL-FABRIC` | On-die mapping and contention: attainable path bandwidth, transfer quantum, sharing groups and bank/port conflicts. | Service and interference matrix for named paths; effective grouping, bank mapping, port count, or physical width only if alternatives are distinguishable. `B/s ÷ clock` alone does not identify wire width. |
| `BB-QUEUES` | Backpressure and usable in-flight capacity: matrix result/operand paths, local copies, and communication. | Effective outstanding-work limit or bracket for each route and message size. A saturation knee does not distinguish a FIFO depth from credits or another bottleneck. |
| `BB-SYNC` | Local signal/wait, completion-to-consumer and dependent synchronization cost. | Scoped incremental delay by primitive and participants. Where notification and data movement cannot be separated, report a combined interval instead of a standalone semaphore latency. |
| `BB-DMA` | Local HBM/CMEM↔VMEM route startup, steady service, and concurrency with compute. | Direction-specific startup and payload service, and overlap/interference bound for the stated route. This is a separate transfer measurement, not the default pilot for compute parameters. |
| `BB-SPARSE` | SparseCore local service and cross-channel contention. | Realized gather/scatter/reduce/sort startup and service under specified active subcores, footprint and access distribution. No attribution to SparseCore without route evidence. |
| `BB-CAE` | CAE collective startup, service and overlap with TensorCore work. | Scope to a verified CAE realization, named collective, participants, payload and placement. Report absolute timing independently of published relative claims. |
| `BB-LINK` | Route startup, payload rate and directional sharing for same-chiplet, D2D and off-chip ICI transfers. | Endpoint-to-endpoint latency and service by message size, route and direction; keep one-way and round-trip results separate. Requested byte rate need not equal link traffic. |
| `BB-SWITCH` | Router/switch contention, hop-dependent cost, and effective scheduling or routing constraints. | Route-level interference and an incremental hop bound only where route/endpoints are independently known. Physical radix, flit width, virtual channels and arbitration may remain unidentifiable. |

### Result scope and handoff

- **Validation:** Record whether the claim is corroborated, contradicted, or
  inconclusive at the same scope. Keep metadata-only, unsupported and
  not-evaluated rows explicit; a target without an available device is not a
  failed check.
- **Inference:** Report a scoped estimate with units and uncertainty, a bound,
  or `underconstrained` when multiple explanations survive. Keep direct timing
  and interpretation separate. The [execution-ID study](20261123-1437-tpu-findings-execution-join-scalesim.md)
  qualifies only some TPU7x **module** spans on its pinned stack; it does not
  qualify a native per-op timer or clock. See the [tool findings](20261117-1646-tpu-findings-compiler-profiler-simulator.md).
- **Target scope:** Key both lanes by exact SKU, core mode and placement,
  runtime/compiler, dtype, realized operation or route, and timing domain.
  The available TPU7x evidence is the starting point for compute and local
  operand paths. Other SKUs remain separate and unevaluated for this inventory;
  transfer and fabric items do not become prerequisites for the first compute
  probes merely because they are listed here.
- **Next document:** For each ID, the brainstorm will assign an observation or
  experiment, controls, and an acceptance or downgrade rule, or state why no
  credible observation is available. One experiment may cover several IDs,
  but the result must say which parameter each observation supports.

## Sources and reproducibility

**Papers and author material**

- **P1** — Jouppi et al., [In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/pdf/1704.04760), ISCA 2017, §2 and Figs. 1–2.
- **P2** — Norrie et al., [The Design Process for Google's Training Chips: TPUv2 and TPUv3](https://doi.org/10.1109/MM.2021.3058217), IEEE Micro 2021, TPUv2 Core/Memory System and TPUv3 sections; [inspected full-text copy](https://gwern.net/doc/ai/scaling/hardware/2021-norrie.pdf).
- **P3** — Jouppi et al., [TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/pdf/2304.01433v3), ISCA 2023, §§1–3 and Table 4.
- **P4** — Google authors, [Scalable Machine Learning Training Infrastructure for Online Ads Recommendation and Auction Scoring Modeling at Google](https://arxiv.org/pdf/2501.10546), §II-B; HBM scopes and TensorCore/SparseCore roles.
- **P5** — [Ragged Paged Attention: A High-Performance and Flexible LLM Inference Kernel for TPU](https://arxiv.org/html/2604.15464v1), 2026 preprint, §2.1, Table 1 and Figs. 1–2; Ironwood programming/data-layout description.
- **P6** — Jouppi et al., [Ten Lessons From Three Generations Shaped Google's TPUv4i](https://doi.org/10.1109/ISCA52012.2021.00010), ISCA 2021; [inspected full-text copy](https://markgottscho.com/cv/papers/2021_NJouppi_ISCA.pdf), Table 1, §3 and Fig. 5 (DMA/OCI/compute), and §5 (CMEM read/write).
- **P7** — Jouppi, Lakshmanamurthy, Young and Patterson, [Google's Training Supercomputers from TPU v2 to Ironwood](https://arxiv.org/pdf/2606.15870v1), 2026 author manuscript, Table 1, *Architecture Evolution Over Time*, and Footnote 4 (per-direction ICI convention).
- **P8** — Dang et al., [SCALE-Sim TPU: Validating and Extending SCALE-Sim for TPUs](https://arxiv.org/html/2603.22535), §§4–5; kernel/fusion latency and fitted mapping, not a native execution-unit timing table.

**Google Cloud sources**

- **C0** — [TPU system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), read alongside model-specific specs; its broad chronology of MXU geometry is not a description of inference ASIC v1.
- **C2, C3, C4, C5e, C5p, C6, C7** — SKU architecture docs: [v2](https://docs.cloud.google.com/tpu/docs/v2), [v3](https://docs.cloud.google.com/tpu/docs/v3), [v4](https://docs.cloud.google.com/tpu/docs/v4), [v5e](https://docs.cloud.google.com/tpu/docs/v5e), [v5p](https://docs.cloud.google.com/tpu/docs/v5p), [v6e](https://docs.cloud.google.com/tpu/docs/v6e), [TPU7x](https://docs.cloud.google.com/tpu/docs/tpu7x).
- **C8** — [TPU 8t and TPU 8i technical deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive), 2026-04-22.
- **C9** — [Introducing TPU 8tx and TPU 8i Max](https://cloud.google.com/blog/topics/ai-infrastructure/tpu-8tx-and-tpu-8i-max), 2026-11-09.
- **C10** — [How to use Google microbenchmarks for evaluating TPU performance](https://developers.googleblog.com/en/how-to-use-google-microbenchmarks-for-evaluating-tpu-performance/), benchmark categories and timing scopes.

**Compiler and programming sources**

- **J1** — JAX [`tpu_info.py` at `dc4af684`](https://raw.githubusercontent.com/jax-ml/jax/dc4af684446e65ee98eee8090e1ff6f8211473fb/jax/_src/tpu_info.py). Live download matched the repo's pinned SHA-256 `ae2ca34b595a5749cee2f9d9c71078694800cf873352db60289be2d3392da80e`. Values are source metadata, not measurements.
- **J2, J3** — JAX [Writing TPU kernels with Pallas](https://docs.jax.dev/en/latest/pallas/tpu/details.html) and [Pallas core-specific programming](https://docs.jax.dev/en/latest/pallas/tpu/core_map.html); layout, memory spaces, and device/core distinction.
- **J4, J6** — OpenXLA [SparseCore deep dive](https://openxla.org/xla/sparsecore) and JAX [SparseCore kernel writing](https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html); the latter is an API view, not a replacement for physical chip counts.
- **J5** — JAX Scaling Book, [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/), MXU throughput example and Appendix B.

## Request, verbatim

```text
Let's list the microarchitecture of TPUs first, web probing different generations of TPU first, persist that in a findigns doc for review.
```

```text
identify the micro-architecture parameters like latency, and width and internal path/bus/switches specs?
```

```text
continue
```

```text
are you aware of https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive ?
```

```text
The purpose of u-arch probing is 1) validate the claimed/published u-Arch parameters, 2) blackbox probing of other/unpublished parameters.
Now in that context, update the findings doc to list the parameters we need to check/infer.
Then we will update the brainstorming doc with methods to get each of parameters on that list.
```

## Revision History

| Revision | UTC timestamp | Change |
|---|---|---|
| r3 | 2026-11-26T00:12:10Z | Replaced the broad gap list with separate, stable-ID inventories for validating published claims and inferring unpublished parameters. Added per-item outcomes, scope limits and the handoff contract; probe methods remain for the future brainstorm update. |
| r2 | 2026-11-26T00:02:28Z | Added a sourced timing, width, datapath, and switch ledger from the TPUv4i full paper, cross-generation architecture survey, and Google Cloud's TPU 8t/8i technical deep dive. Confirmed two physical v2 SparseCores and separated the conflicting Ironwood register descriptions. Expanded the unknowns to cover local operand-path and route-level measurement boundaries. |
| r1 | 2026-11-25T22:26:48Z | Created the public-source inventory through TPU 8tx and 8i Max, with the pinned JAX metadata and generation-specific evidence boundaries. |
