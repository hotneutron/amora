"""Matched VPU loop fixtures. Interpret mode is only a CPU semantic control."""
from __future__ import annotations

from .artifacts import digest


CHAIN_COUNTS = (1, 2, 4, 8)
GROUP_WIDTHS = (8, 16)


def inputs(tile, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    values = rng.integers(-1024, 1024, size=(11, *tile)).astype(np.float32) / np.float32(2048)
    # Runtime-valued coefficients near one retain sensitivity to loop length.
    values[8] = 1 - rng.integers(1, 5, size=tile).astype(np.float32) / np.float32(2048)
    values[9] /= np.float32(1024)
    return values


def input_digest(values):
    return digest({"shape": list(values.shape), "dtype": str(values.dtype), "bytes_hex": values.tobytes().hex()})


def reference(values, groups, mode, chains=1, width=8):
    result = values.astype("float64")
    salt = 1
    if mode != "stage":
        for i in range(groups):
            if mode == "chain":
                for j in range(width):
                    k = j % chains
                    result[k] = result[k] * result[8] + result[9]
            salt = ((salt * 33) ^ (i + 1)) & 65535
    result[10] += salt & 15
    return result.astype("float32")


def check(actual, expected, device=None):
    import numpy as np

    placed = device is None or actual.devices() == {device}
    actual = np.asarray(actual)
    matches = bool(actual.dtype == expected.dtype and actual.shape == expected.shape
                   and np.allclose(actual, expected, rtol=3e-4, atol=3e-6))
    return {"passed": placed and matches, "matches_oracle": matches, "placement_matches": placed,
            "rtol": 3e-4, "atol": 3e-6}


def kernel_program(tile, mode, chains=1, width=8, *, interpret=False):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if mode not in ("stage", "loop", "chain") or chains not in CHAIN_COUNTS or width not in GROUP_WIDTHS:
        raise ValueError("invalid VPU fixture variant")
    shape = (11, *tile)

    def kernel(count_ref, value_ref, out_ref):
        # All variants have identical external I/O and observable endpoint tiles.
        values = tuple(value_ref[i, :, :] for i in range(8))
        a, b = value_ref[8, :, :], value_ref[9, :, :]

        def inner(i, carry):
            states, salt = carry
            if mode == "chain":
                updated = list(states)
                for j in range(width):
                    k = j % chains
                    updated[k] = updated[k] * a + b
                states = tuple(updated)
            return states, ((salt * 33) ^ (i + 1)) & 65535

        initial = (values, jnp.int32(1))
        values, salt = initial if mode == "stage" else jax.lax.fori_loop(0, count_ref[0], inner, initial)
        for i, state in enumerate(values):
            out_ref[i, :, :] = state
        out_ref[8, :, :] = a
        out_ref[9, :, :] = b
        out_ref[10, :, :] = value_ref[10, :, :] + (salt & 15).astype(jnp.float32)

    block = pl.BlockSpec(shape, lambda _count: (0, 0, 0), memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=(),
                                             in_specs=[block], out_specs=block),
        name=f"amora_microarch_{mode}_{chains}_{width}", interpret=interpret,
    )


def case_points(case):
    if case["case"] == "vpu-layout":
        return [("chain", 1, 8, 1)]
    groups = sorted([*case["groups"], case["holdout"]])
    return [
        (mode, chains, width, n)
        for mode, chains, width in [("stage", 1, 8), ("loop", 1, 8)]
        + [("chain", k, w) for w in GROUP_WIDTHS for k in CHAIN_COUNTS]
        for n in groups
    ]


def point_id(point):
    mode, chains, width, n = point
    return f"{mode}-{chains}-{width}-{n}"
