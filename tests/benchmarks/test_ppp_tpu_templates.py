from __future__ import annotations

import builtins
import json
from dataclasses import replace

import pytest

from amora.benchmarking.materialize import _manifest_digest, case_key, materialize_benchmark, shape_key, write_manifest
from amora.benchmarking.schema import BenchmarkCase, CaseSetManifest
from benchmark_generators.ppp_canonical.tpu_templates import (
    Unsupported, build_program, contract_for_case, inspect_manifest, list_templates, prepare,
)
from benchmark_generators.ppp_canonical.tpu_templates.prepare import make_inputs


TARGET = {"vendor": "nvidia", "family": "hopper", "arch_profile": "sm_90_h100"}
SHAPES = {
    "aligned_gemm_fp16": {"M": 4, "N": 7, "K": 17},
    "embedding": {"B": 2, "S": 5, "D": 7, "V": 13, "U": 9},
    "flash_attention_fwd": {"B": 1, "S": 259, "D": 5, "H": 2},
    "flashmla_dense_decode": {"B": 1, "S": 133, "H": 1},
    "gelu": {"N": 31},
    "gelu_gemm_fp16": {"M": 4, "N": 7, "K": 17},
    "megamoe_fp8": {"B": 2, "S": 3, "D": 1027, "E": 3},
    "rmsnorm": {"B": 2, "N": 3, "D": 17},
    "rmsnorm_gemm_fp16": {"M": 4, "N": 7, "K": 17},
}


def _case(kernel, shape=None):
    dimensions = SHAPES[kernel] if shape is None else shape
    key = case_key(benchmark_id="ppp_canonical", benchmark_revision=1, target=TARGET,
                   kernel_id=kernel, kernel_revision=1, shape=dimensions)
    return BenchmarkCase(key, "ppp_canonical", 1, "generator", kernel, 1, dimensions,
                         shape_key(dimensions), "sweep")


def _manifest(tmp_path, case):
    fields = dict(benchmark_id="ppp_canonical", benchmark_revision=1, definition_kind="generator",
                  target=TARGET, generator={"seed": 123}, requested_case_count=1)
    digest = _manifest_digest(**fields, cases=[case])
    manifest = CaseSetManifest(**fields, materialized_case_count=1, cases=(case,), case_set_digest=digest)
    return write_manifest(manifest, tmp_path / "manifest.json")


def _attention_reference(np, q, k, v):
    # Direct port of the canonical CUDA launch indexing to a serial oracle.
    length, hidden = q.shape[-2:]
    sample, window = (8, 4) if v is not None else (4, 2)
    result = np.zeros_like(q)
    q, k = q.astype(np.float64), k.astype(np.float64)
    if v is not None:
        v = v.astype(np.float64)
    for tile, start in enumerate(range(0, length, 64)):
        acc = np.zeros(q.shape[:2] + (hidden,), dtype=np.float64)
        for qi in range(start, min(start + sample, length)):
            for kt in range(max(0, tile + 1 - window), tile + 1):
                for ki in range(kt * 64, min(kt * 64 + sample, length)):
                    acc += np.exp(q[:, :, qi, :] * k[:, :, ki, :] * 1.0e-4)
                    if v is not None:
                        acc += v[:, :, ki, :] * 1.0e-4
        for lane in range(256):
            row, column = start + lane % 64, lane // 64
            if row < length and column < hidden:
                result[:, :, row, column] = acc[:, :, lane::256].sum(axis=-1).astype(np.float16)
    return result


def _reference(np, kernel, arrays, *, round_prepass=True):
    x, *rest = arrays
    if kernel in ("flash_attention_fwd", "flashmla_dense_decode"):
        return _attention_reference(np, x, rest[0], rest[1] if len(rest) == 2 else None)
    if kernel == "embedding":
        return x[rest[0], :]
    if kernel == "megamoe_fp8":
        weights, = rest
        expected = np.zeros((x.shape[0], 8, min(256, x.shape[1])), dtype=np.float16)
        for token in range(x.shape[0]):
            for slot in range(8):
                expert = (token * 8 + slot) % weights.shape[0]
                for lane in range(expected.shape[2]):
                    total = sum(int(x[token, d]) * int(weights[expert, d]) for d in range(lane, min(1024, x.shape[1]), 256))
                    expected[token, slot, lane] = total * 0.0001
        return expected
    x = x.astype(np.float64)
    if kernel in ("gelu", "gelu_gemm_fp16"):
        x = x / 2 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    elif kernel in ("rmsnorm", "rmsnorm_gemm_fp16"):
        x = x / np.sqrt(np.mean(np.square(x), axis=1, keepdims=True) + 0.000001)
        if kernel == "rmsnorm":
            x = x * rest[0]
    if kernel in ("aligned_gemm_fp16", "gelu_gemm_fp16", "rmsnorm_gemm_fp16"):
        if round_prepass:
            x = x.astype(np.float16).astype(np.float64)
        x = x @ rest[0].astype(np.float64)
    return x.astype(np.float16)


def test_catalog_and_inspection_do_not_import_frameworks(tmp_path, monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in ("jax", "numpy", "libtpu"):
            raise AssertionError("framework import during metadata inspection")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    listing = list_templates()
    assert {item["kernel_id"] for item in listing} == set(SHAPES)
    assert len(listing) == 9
    case = _case("gelu")
    result = inspect_manifest(_manifest(tmp_path, case), case.case_key).describe()
    assert result["case_key"] == case.case_key
    assert result["output"] == {"name": "out", "shape": (31,), "dtype": "float16"}
    assert result["native_qualified"] is False


def test_cli_rejects_implicit_device(tmp_path, capsys):
    from benchmark_generators.ppp_canonical.tpu_templates.__main__ import main

    case = _case("gelu")
    path = _manifest(tmp_path, case)
    assert main(["prepare", "--manifest", str(path), "--case-key", case.case_key, "--device", "tpu"]) == 2
    assert capsys.readouterr().out == (
        '{\n  "detail": "expected explicit cpu:<local-index> or tpu:<local-index> device",\n'
        '  "status": "invalid_request"\n}\n'
    )


def test_consumes_existing_canonical_manifest(tmp_path):
    manifest = materialize_benchmark("ppp_canonical", target=TARGET, case_count=1, seed=1,
                                     include_kernels=("rmsnorm",))
    path = write_manifest(manifest, tmp_path / "generated.json")
    original_bytes = path.read_bytes()
    case = manifest.cases[0]
    selection = inspect_manifest(path, case.case_key, max_bytes=2**31 - 1)
    assert selection.case_set_digest == manifest.case_set_digest
    assert dict(selection.contract.shape) == dict(case.shape)
    assert path.read_bytes() == original_bytes


def test_manifest_rejects_digest_changes_and_coerced_shapes(tmp_path):
    case = _case("gelu")
    path = _manifest(tmp_path, case)
    doc = json.loads(path.read_bytes())
    doc["generator"]["seed"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError) as invalid_digest:
        inspect_manifest(path, case.case_key)
    assert str(invalid_digest.value) == "canonical manifest digest mismatch"
    doc["cases"][0]["shape"]["N"] = True
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError) as invalid_shape:
        inspect_manifest(path, case.case_key)
    assert str(invalid_shape.value) == "manifest is not in canonical case-set format"


def test_shape_and_budget_fail_before_framework_import(tmp_path, monkeypatch):
    unbound = _case("gelu", {"N": 4096})
    path = _manifest(tmp_path, unbound)
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in ("jax", "numpy"):
            raise AssertionError("allocated before template budget rejection")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(Unsupported) as error:
        prepare(path, unbound.case_key, device="cpu:0", max_bytes=1024)
    assert error.value.reason == "buffer_budget_exceeded"
    assert contract_for_case(_case("gelu", {"N": 4}), max_bytes=1024).estimated_bytes <= 1024
    with pytest.raises(ValueError):
        contract_for_case(_case("embedding", {"B": 1, "S": 1, "D": 2, "V": 3, "U": 4}))
    with pytest.raises(ValueError):
        contract_for_case(replace(_case("gelu"), kernel_revision=2))


@pytest.mark.parametrize("kernel", SHAPES)
def test_template_against_independent_oracle(tmp_path, kernel):
    jax = pytest.importorskip("jax")
    np = pytest.importorskip("numpy")
    case = _case(kernel)
    path = _manifest(tmp_path, case)
    selection = inspect_manifest(path, case.case_key)
    arrays = make_inputs(selection)
    ready = prepare(path, case.case_key, device="cpu:0")
    expected = _reference(np, kernel, arrays)
    actual = ready.run()
    assert actual.shape == selection.contract.output.shape
    assert actual.dtype.name == selection.contract.output.dtype
    assert actual.devices() == {jax.devices("cpu")[0]}
    np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-4, rtol=8e-4)
    if kernel in ("gelu_gemm_fp16", "rmsnorm_gemm_fp16"):
        assert np.any(expected != _reference(np, kernel, arrays, round_prepass=False))
        np.testing.assert_array_equal(actual, expected)
    if kernel == "embedding":
        products = [(i * 1664525 + 1013904223) & 0xFFFFFFFF for i in range(10)]
        ids = [(value ^ (value >> 16)) % 9 for value in products]
        np.testing.assert_array_equal(arrays[1], ids)
    if kernel == "megamoe_fp8":
        # Distinct routes for one token remain observable instead of racing.
        assert np.any(actual[0, 0, :] != actual[0, 1, :])
        np.testing.assert_array_equal(actual[:, 0, :], actual[:, 3, :])
    assert ready.metadata["status"] == "prepared"
    assert ready.metadata["native_qualified"] is False


def test_explicit_device_errors_never_fall_back(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    from amora.backends.tpu import portable_core_v2
    from amora.benchmarking.portable_v2.contracts import Blocked

    case = _case("gelu")
    path = _manifest(tmp_path, case)
    with pytest.raises(Unsupported) as missing:
        prepare(path, case.case_key, device="cpu:9999")
    assert missing.value.reason == "device_unavailable"

    def deny(device):
        assert device == "tpu:7"
        raise Blocked("ownership_unavailable", "test target is busy")

    monkeypatch.setattr(portable_core_v2, "Target", deny)
    with pytest.raises(Unsupported) as busy:
        prepare(path, case.case_key, device="tpu:7")
    assert busy.value.reason == "ownership_unavailable"


@pytest.mark.parametrize("kernel", SHAPES)
def test_offline_ironwood_lowering_never_executes_hardware(kernel):
    jax = pytest.importorskip("jax", minversion="0.12.0")
    contract = contract_for_case(_case(kernel))
    args = tuple(jax.ShapeDtypeStruct(spec.shape, spec.dtype) for spec in contract.inputs)
    mesh = jax.sharding.AbstractMesh((), (), abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"))
    with jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(build_program(contract)).trace(*args).lower(lowering_platforms=("tpu",))
    assert lowered.out_info.shape == contract.output.shape
    assert lowered.out_info.dtype.name == contract.output.dtype
    assert lowered.compiler_ir("stablehlo").operation.verify()
