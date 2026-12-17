# TPU templates for canonical PPP workloads

The TPU template set consumes the same case keys, revisions, and shapes as the
[canonical PPP generator](../../benchmark_generators/ppp_canonical/generator.py).
It has its own template revision and source digest. It does not change CUDA
replay, the CUDA-only `classify` and `detail` commands, or Portable-core V2.

## Inspect or prepare a case

Use an existing canonical manifest, including one materialized for CUDA. The
manifest's target identifies its original case set; `--device` selects the
separate TPU template realization. Neither the manifest nor the case keys are
rewritten. To see available templates without NumPy or JAX:

```bash
python -m benchmark_generators.ppp_canonical.tpu_templates list
```

Set `MANIFEST` to a canonical `manifest.json` and `CASE_KEY` to an exact key
from `cases[].case_key` in that manifest. Inspection verifies its case-set
digest, the case identity, and the tensor/temporary byte estimate before
allocating inputs. Some large CUDA cases exceed the default 256 MiB estimate
limit. Supply `--max-bytes` only within the resources approved for that run.
The estimate is not a compiler peak-memory measurement.

```bash
python -m benchmark_generators.ppp_canonical.tpu_templates inspect   --manifest "$MANIFEST" --case-key "$CASE_KEY"
python -m benchmark_generators.ppp_canonical.tpu_templates prepare   --manifest "$MANIFEST" --case-key "$CASE_KEY" --device cpu:0
```

`prepare` generates nonconstant operands deterministically, stages them on the
named local device, compiles the function, and returns metadata including the
input and StableHLO digests. It does not time or dispatch the executable. CPU
preparation is a semantic control. On an exclusive host with the
[locked TPU runtime](tpu-backend.md#reproduce-the-runtime), use `--device tpu:0`;
the TPU path uses the existing ownership and generation gates. A missing
runtime or unsupported device/compile path is an error, not a CPU fallback.
Python callers may invoke `prepare(..., device="tpu:0").run()` in the approved
single-device process and synchronize the result themselves. Use an isolated
process with `JAX_PLATFORMS=cpu` when calling the CPU API as a control.

## Numerical and realization contracts

| Canonical kernel | TPU template |
|---|---|
| `aligned_gemm_fp16` | FP16 operands, FP32 accumulation requested, FP16 output. |
| `embedding` | FP16 row gather with the CUDA fixture's pattern-0 index hash and vocabulary limit. No CUDA L2 flush. |
| `gelu` | FP32 tanh formula, FP16 storage. |
| `gelu_gemm_fp16` | GELU on the logical `M×K` operand, rounded to FP16 before the dot. |
| `rmsnorm` | FP32 mean-square, `1e-6` epsilon and gamma, with FP16 storage. |
| `rmsnorm_gemm_fp16` | No-gamma RMSNorm on logical rows, rounded to FP16 before the dot. |
| `flash_attention_fwd` | The canonical 64-position tiles sample 8 query/KV rows and up to 4 KV blocks; preserve the lane-to-output mapping and fill unwritten entries with zero. |
| `flashmla_dense_decode` | The canonical 576-wide, 64-position tiles sample 4 query/KV rows and up to 2 KV blocks. Preserve strided per-lane sums; fill unwritten entries with zero. |
| `megamoe_fp8` | The canonical byte-input fixture samples up to 1,024 hidden elements per token with 8 routes. Keep each route's active lane results separately instead of racing over one token output. This is not a native FP8 kernel. |

The three sampled templates do not implement full FlashAttention, FlashMLA, or
expert routing. Physical layout, reduction order, cache state, and compiled
fusion may differ from CUDA; a shared case ID does not make timings or byte
traffic interchangeable. FP16 store boundaries are explicit in the program;
no claim is made about the TPU's native instruction sequence.

## Validation boundary

The focused tests check numerical outputs on CPU JAX with independent NumPy
oracles and lower all nine small contracts to StableHLO for an abstract TPU7x.
Neither check executes or qualifies native TPU hardware. Native execution,
profiling, and performance comparison are not published by this template set.
