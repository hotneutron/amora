# Tracker: TPU microarchitecture probes across generations

Plan: [all-generation TPU microarchitecture probes](../20261204-1904-plan-tpu-microarchitecture-probes-all-generations.md).

## Request, verbatim

```text
execute the plan
```

## Package gates

| Package | Preflight | Control | Results |
|---|---|---|---|
| Inventory and observation | All 455 catalog rows and the single-core placement gate implemented; TPU7x ownership check denied launch | CPU-only coverage, alias, lock and placement-gate controls passed | `resource_busy` on initial access; latest authentication denied. No native receipt |
| Vector pilot and scalar/cross-lane extension | Frozen template, paired timing, numerical oracles, and optional trace diagnostics implemented | CPU interpretation and abstract TPU lowering passed; old captures replayed offline | TPU7x pilot not run; scalar/XLU extension awaits native controls |
| Matrix execution | Catalogued; depends on compute pilot and exact explicit matrix witness | Not run | Not implemented or evaluated |
| Scheduling and local operand paths | Catalogued; depends on pilot controls and route-specific witnesses | Not run | Not implemented or evaluated |
| Local transfer and memory | Catalogued; separate campaign, approved route and ownership required | Not run | Not implemented or evaluated |
| Sparse and collective engines | Catalogued; exact SparseCore or CAE attribution and ownership required | Not run | Not implemented or evaluated |
| Fabric and switches | Catalogued; exact multi-device ownership, mapped endpoints and route witness required | Not run | Not implemented or evaluated |

## Exact target gates

| SKU | Preflight | Control | Results |
|---|---|---|---|
| v1 | No approved original target or legacy tooling | Not run | Source-only |
| v2 | No approved target or exact runtime verified | Not run | Not evaluated |
| v3 | No approved target or exact runtime verified | Not run | Not evaluated |
| v4i | No approved target or exact runtime verified | Not run | Not evaluated |
| v4 | No approved target or exact runtime verified | Not run | Not evaluated |
| v5e | No approved target; follows the independent port | Not run | Not evaluated |
| v5p | No approved target or core-mode witness | Not run | Not evaluated |
| v6e | No approved target; needed for the independent port | Not run | Not evaluated |
| TPU7x | Initial SSH and lock check passed; accelerator ownership busy. Latest login rejected public-key authentication | Not run | `resource_busy` then authentication denied; no device initialized |
| 8t | No approved target or exact runtime verified | Not run | Not evaluated |
| 8i | No approved target or CAE witness | Not run | Not evaluated |
| 8tx | No approved target or distinct runtime map | Not run | Not evaluated |
| 8i Max | No approved target or package/route witness | Not run | Not evaluated |

The TPU7x scan found 16 accelerator file descriptors across eight xLLM worker
processes and zero inaccessible entries. The installed JAX/jaxlib 0.12.0.1 and
libtpu 0.0.50.1 matched the existing runtime lock. No device initialization,
termination of existing workloads, or fabric change was attempted.

## Local results and resume gate

- The `microarch-coverage` command emits 455 unique SKU/finding pairs and
  separates applicability, implementation, and native admission. The pilot
  template and operator commands are in the [guide](../../docs/development/tpu-microarchitecture.md).
- Focused CPU regression: 47 passed. Full local suite with TPU-marked tests
  excluded: 285 passed, 6 skipped, 2 deselected. The wheel installed in an
  empty environment and listed all baseline probes and 455 microarchitecture
  rows without JAX, libtpu, or NumPy.
- Local evidence manifest: `out/tpu/microarch/20261204-1914-local-execution/manifest.json`
  (ignored workspace output). It binds the coverage matrix, pilot freeze,
  40 CPU-only TPU IR lowerings across ten JAX SKU descriptors, trace replay,
  and sanitized preflight. These lowerings neither execute nor qualify any
  TPU. The offline trace reducer reproduced 272 joins and 217 corroborated
  module spans on the two prior TPU7x captures, not on this pilot.
- Resume only after SSH authorization is restored **and** the allocation is
  exclusive. Recheck ownership and bind the unchanged recipe to fresh
  independent inventory, runtime lock and selected coordinates before launch.
  The first native attempt must retain compile/oracle, timing, and trace
  controls before any parameter admission or cross-generation port. v6e/v5e
  and other native tracks still need approved allocations of their own.

## Revision History

| Revision | UTC timestamp | Change |
|---|---|---|
| r2 | 2026-12-05T04:08:40Z | Recorded the implemented catalog and VPU diagnostics, full CPU/wheel checks, offline lowering and trace replay, and the native gate blocked by busy ownership followed by failed authentication. |
| r1 | 2026-12-05T03:14:14Z | Opened execution gates, checked the reachable TPU7x allocation without initializing JAX, and recorded the busy ownership blocker. |
