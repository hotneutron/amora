"""Pure metadata and validation. Requires neither NumPy nor JAX."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import prod
from pathlib import Path
from types import MappingProxyType

from amora.benchmarking.materialize import _manifest_digest, canonical_json, case_key, load_manifest, shape_key
from benchmark_generators.ppp_canonical.generator import PPP_CANONICAL
from benchmark_generators.ppp_canonical.kernels import KERNELS_BY_ID


TEMPLATE_REVISION = 1
DEFAULT_MAX_BYTES = 256 << 20
WIDTH = {"float16": 2, "int32": 4, "uint8": 1}
TILE = 64
LANES = 256
ATTENTION_SAMPLES = MappingProxyType({"flash_attention_fwd": (8, 4), "flashmla_dense_decode": (4, 2)})
MLA_HIDDEN = 576
TOP_K = 8
SAMPLE_HIDDEN = 1024
GEMMS = frozenset(("aligned_gemm_fp16", "gelu_gemm_fp16", "rmsnorm_gemm_fp16"))


class Unsupported(RuntimeError):
    """The requested realization is unavailable; never choose another backend."""

    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str = "float16"

    @property
    def nbytes(self):
        return prod(self.shape) * WIDTH[self.dtype]


@dataclass(frozen=True)
class Contract:
    case_key: str
    kernel_id: str
    kernel_revision: int
    shape: tuple[tuple[str, int], ...]
    inputs: tuple[Tensor, ...]
    output: Tensor
    semantics: str
    workspace_bytes: int
    template_revision: int = TEMPLATE_REVISION

    @property
    def estimated_bytes(self):
        return sum(tensor.nbytes for tensor in self.inputs) + self.output.nbytes + self.workspace_bytes

    def describe(self):
        return {**asdict(self), "shape": dict(self.shape), "estimated_bytes": self.estimated_bytes,
                "template_source_sha256": source_digest(), "native_qualified": False}


@dataclass(frozen=True)
class Selection:
    contract: Contract
    case_set_digest: str
    seed: int

    def describe(self):
        return {**self.contract.describe(), "case_set_digest": self.case_set_digest, "seed": self.seed}


_SEMANTICS = MappingProxyType({
    "aligned_gemm_fp16": "FP16 operands and output; FP32 dot accumulation",
    "embedding": "FP16 indexed row gather; canonical pattern 0, no CUDA cache flush",
    "flash_attention_fwd": "bounded sampled attention; FP32 sums, FP16 output, zero for unwritten positions",
    "flashmla_dense_decode": "bounded sampled decode; FP32 sums, FP16 output, zero for unwritten positions",
    "gelu": "canonical tanh GELU with FP32 work and FP16 input/output",
    "gelu_gemm_fp16": "FP16 GELU prepass rounding followed by GEMM with FP32 accumulation",
    "megamoe_fp8": "bounded sampled uint8 products; FP16 output per route and active lane, not native FP8",
    "rmsnorm": "gamma-scaled RMSNorm with FP32 work and FP16 input/output",
    "rmsnorm_gemm_fp16": "FP16 no-gamma RMSNorm prepass rounding followed by GEMM with FP32 accumulation",
})


def source_digest():
    sha = sha256()
    for name in ("contracts.py", "prepare.py", "programs.py"):
        sha.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes() + b"\0")
    return sha.hexdigest()


def list_templates():
    return [{"kernel_id": name, "kernel_revision": spec.kernel_revision,
             "shape_axes": spec.shape_dimensions, "semantics": _SEMANTICS[name]}
            for name, spec in KERNELS_BY_ID.items()]


def _signature(kernel, dims):
    if kernel in GEMMS:
        m, n, k = (dims[x] for x in ("M", "N", "K"))
        return (Tensor("x", (m, k)), Tensor("weights", (k, n))), Tensor("out", (m, n)), 4 * (m * n + k * n + 8 * m * k)
    if kernel == "gelu":
        size = (dims["N"],)
        return (Tensor("x", size),), Tensor("out", size), 32 * size[0]
    if kernel == "rmsnorm":
        rows, hidden = dims["B"] * dims["N"], dims["D"]
        return (Tensor("x", (rows, hidden)), Tensor("gamma", (hidden,))), Tensor("out", (rows, hidden)), 16 * rows * hidden
    tokens = dims["B"] * dims["S"]
    if kernel == "embedding":
        hidden = dims["D"]
        return (Tensor("table", (dims["V"], hidden)), Tensor("indices", (tokens,), "int32")), Tensor("out", (tokens, hidden)), 4 * dims["V"] * hidden + 16 * tokens
    if kernel in ATTENTION_SAMPLES:
        hidden = dims["D"] if kernel == "flash_attention_fwd" else MLA_HIDDEN
        size = (dims["B"], dims["H"], dims["S"], hidden)
        arguments = tuple(Tensor(name, size) for name in (("q", "k", "v") if kernel == "flash_attention_fwd" else ("q", "kv")))
        groups = dims["B"] * dims["H"] * ((dims["S"] + TILE - 1) // TILE)
        return arguments, Tensor("out", size), groups * (32 * max(hidden, LANES) + 4 * TILE * max(hidden, 4))
    if kernel == "megamoe_fp8":
        hidden = dims["D"]
        active = min(hidden, LANES)
        padded = ((min(hidden, SAMPLE_HIDDEN) + active - 1) // active) * active
        workspace = 16 * tokens * TOP_K * active + (tokens + dims["E"]) * padded
        return ((Tensor("x", (tokens, hidden), "uint8"), Tensor("weights", (dims["E"], hidden), "uint8")),
                Tensor("out", (tokens, TOP_K, active)), workspace)
    raise ValueError("unknown TPU template kernel")


def contract_for_case(case, *, max_bytes=DEFAULT_MAX_BYTES):
    if (case.benchmark_id, case.benchmark_revision, case.definition_kind) != (
        PPP_CANONICAL.benchmark_id, PPP_CANONICAL.benchmark_revision, PPP_CANONICAL.definition_kind,
    ):
        raise ValueError("expected a canonical PPP generator case at the supported revision")
    spec = KERNELS_BY_ID.get(case.kernel_id)
    if spec is None or case.kernel_revision != spec.kernel_revision:
        raise ValueError("unsupported canonical kernel or revision")
    dims = case.shape
    if set(dims) != set(spec.shape_dimensions) or any(type(v) is not int or not 0 < v <= 2**31 - 1 for v in dims.values()):
        raise ValueError("invalid canonical shape axes or dimensions")
    if not isinstance(case.shape_key, str) or case.shape_key != shape_key(dict(dims)):
        raise ValueError("canonical shape_key does not match shape")
    if case.kernel_id == "embedding" and dims["U"] > min(dims["B"] * dims["S"], dims["V"]):
        raise ValueError("embedding U exceeds rows or vocabulary size")
    if type(max_bytes) is not int or not 0 < max_bytes <= 2**31 - 1:
        raise ValueError("max_bytes must be a positive signed 32-bit integer")
    inputs, output, workspace = _signature(case.kernel_id, dims)
    contract = Contract(case.case_key, case.kernel_id, case.kernel_revision, tuple(sorted(dims.items())), inputs,
                        output, _SEMANTICS[case.kernel_id], workspace)
    if contract.estimated_bytes > max_bytes:
        raise Unsupported("buffer_budget_exceeded", f"estimated payload and workspace ({contract.estimated_bytes} bytes) exceeds {max_bytes}")
    return contract


def inspect_manifest(path, selected_key, *, max_bytes=DEFAULT_MAX_BYTES):
    # The shared legacy loader normalizes types. Require a lossless round trip
    # before accepting its result as an immutable canonical source.
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = load_manifest(path)
    if canonical_json(raw) != canonical_json(manifest.to_dict()):
        raise ValueError("manifest is not in canonical case-set format")
    if (manifest.schema_version, manifest.benchmark_id, manifest.benchmark_revision, manifest.definition_kind) != (
        1, PPP_CANONICAL.benchmark_id, PPP_CANONICAL.benchmark_revision, PPP_CANONICAL.definition_kind,
    ):
        raise ValueError("expected a supported canonical PPP case-set manifest")
    keys = [row.case_key for row in manifest.cases]
    if not keys or sorted(set(keys)) != keys or len(keys) != manifest.requested_case_count:
        raise ValueError("manifest has missing, unordered or duplicate cases")
    expected = _manifest_digest(benchmark_id=manifest.benchmark_id, benchmark_revision=manifest.benchmark_revision,
                                definition_kind=manifest.definition_kind, target=dict(manifest.target),
                                generator=dict(manifest.generator), requested_case_count=manifest.requested_case_count,
                                cases=list(manifest.cases))
    if expected != manifest.case_set_digest:
        raise ValueError("canonical manifest digest mismatch")
    if selected_key not in keys:
        raise ValueError("case key not in canonical manifest")
    case = manifest.cases[keys.index(selected_key)]
    if selected_key != case_key(benchmark_id=case.benchmark_id, benchmark_revision=case.benchmark_revision,
                                target=dict(manifest.target), kernel_id=case.kernel_id,
                                kernel_revision=case.kernel_revision, shape=dict(case.shape)):
        raise ValueError("canonical case identity does not match its workload")
    seed = manifest.generator.get("seed")
    if type(seed) is not int:
        raise ValueError("canonical generator seed must be an integer")
    return Selection(contract_for_case(case, max_bytes=max_bytes), expected, seed)
