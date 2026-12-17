"""Deterministic inputs and explicit single-device preparation."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re
from typing import Any

from .contracts import DEFAULT_MAX_BYTES, Unsupported, inspect_manifest
from .programs import build_program


def device_target(device):
    match = re.fullmatch(r"(cpu|tpu):([0-9]{1,4})", device)
    if match is None:
        raise ValueError("expected explicit cpu:<local-index> or tpu:<local-index> device")
    return match[1], int(match[2])


def make_inputs(selection):
    """Generate a reproducible, nonconstant input set for a checked selection."""
    import numpy as np

    contract = selection.contract
    # The same canonical workload and seed use the same values on every target.
    key = repr((selection.seed, contract.kernel_id, contract.kernel_revision, contract.shape)).encode()
    rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "big"))
    dims = dict(contract.shape)
    arrays = []
    for spec in contract.inputs:
        if spec.name == "indices":
            ids = np.arange(spec.shape[0], dtype=np.uint32)
            ids *= np.uint32(1664525)
            ids += np.uint32(1013904223)
            ids ^= ids >> np.uint32(16)
            ids %= np.uint32(dims["U"])
            array = ids.astype(np.int32)
        elif spec.dtype == "uint8":
            array = rng.integers(1, 16, size=spec.shape, dtype=np.uint8)
        else:
            x = rng.random(size=spec.shape, dtype=np.float32)
            x -= np.float32(-0.5 if spec.name == "gamma" else 0.5)
            array = x.astype(np.float16)
        arrays.append(array)
    return tuple(arrays)


@dataclass(frozen=True)
class Prepared:
    """A compiled template and its bound operands, not a qualification receipt."""

    executable: Any
    operands: tuple[Any, ...]
    metadata: dict
    stablehlo: str

    def run(self):
        """Dispatch once on the explicitly bound device. No timing is collected."""
        return self.executable(*self.operands)


def prepare(path, selected_key, *, device, max_bytes=DEFAULT_MAX_BYTES):
    platform, index = device_target(device)
    selection = inspect_manifest(path, selected_key, max_bytes=max_bytes)
    target = None
    if platform == "tpu":
        from amora.backends.tpu.portable_core_v2 import Target
        from amora.benchmarking.portable_v2.contracts import Blocked

        try:
            target = Target(device)
        except Blocked as error:
            raise Unsupported(error.reason, str(error)) from error
        jax, selected, identity = target.jax, target.device, target.identity
    else:
        try:
            import jax
            selected = jax.local_devices(backend="cpu")[index]
        except ImportError as error:
            raise Unsupported("runtime_missing", str(error)) from error
        except (IndexError, RuntimeError) as error:
            raise Unsupported("device_unavailable", f"requested {device} is unavailable") from error
        identity = {"platform": "cpu", "placement": str(selected), "purpose": "semantic control"}
    if selected.platform != platform:
        raise Unsupported("device_mismatch", f"requested {platform}, selected {selected.platform}")

    try:
        arrays = make_inputs(selection)
        for spec, array in zip(selection.contract.inputs, arrays, strict=True):
            if array.shape != spec.shape or array.dtype.name != spec.dtype:
                raise ValueError(f"input {spec.name} does not match its template contract")
        operands = tuple(jax.device_put(array, selected) for array in arrays)
        for operand in operands:
            operand.block_until_ready()
            if operand.devices() != {selected}:
                raise Unsupported("device_mismatch", "staged operand is not on the requested device")
        program = build_program(selection.contract)
        lowered = jax.jit(program).lower(*operands)
        stablehlo = str(lowered.compiler_ir("stablehlo"))
        executable = lowered.compile()
        out = executable.out_info
        if out.shape != selection.contract.output.shape or out.dtype.name != selection.contract.output.dtype:
            raise Unsupported("output_contract_mismatch", "compiled output shape or dtype changed")
        if out.sharding is None or out.sharding.device_set != {selected}:
            raise Unsupported("device_mismatch", "compiled output is not bound to the requested device")
    except ImportError as error:
        raise Unsupported("runtime_missing", str(error)) from error
    except (RuntimeError, NotImplementedError, ValueError) as error:
        if isinstance(error, Unsupported):
            raise
        raise Unsupported("preparation_failed", str(error)) from error
    finally:
        if target is not None and not target.finish()[1]:
            raise Unsupported("ownership_unavailable", "TPU ownership changed during preparation")
    metadata = {**selection.describe(), "device": device, "target": identity, "jax_version": jax.__version__,
                "status": "prepared", "stablehlo_sha256": sha256(stablehlo.encode()).hexdigest(),
                "input_sha256": {spec.name: sha256(memoryview(array).cast("B")).hexdigest()
                                 for spec, array in zip(selection.contract.inputs, arrays, strict=True)}}
    return Prepared(executable, operands, metadata, stablehlo)
