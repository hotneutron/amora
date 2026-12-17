"""Pure JAX programs; import JAX only when building a callable."""
from __future__ import annotations

from .contracts import ATTENTION_SAMPLES, GEMMS, LANES, SAMPLE_HIDDEN, TILE, TOP_K


def _gelu(jnp, values):
    x = values.astype(jnp.float32)
    return (0.5 * x * (1 + jnp.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))).astype(jnp.float16)


def _rmsnorm(jnp, lax, values, gamma=None):
    x = values.astype(jnp.float32)
    y = x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1.0e-6)
    return (y if gamma is None else y * gamma.astype(jnp.float32)).astype(jnp.float16)


def _sampled_attention(jnp, lax, queries, keys, values, samples, window):
    batch, heads, length, hidden = queries.shape
    blocks = (length + TILE - 1) // TILE
    block = jnp.arange(blocks, dtype=jnp.int32)
    nblocks = jnp.minimum(block + 1, window)
    first = block + 1 - nblocks

    def query_step(qoff, accumulator):
        qrow = block * TILE + qoff
        q = jnp.take(queries, jnp.minimum(qrow, length - 1), axis=2).astype(jnp.float32)

        def kv_step(step, acc):
            kvblock, offset = step // samples, step % samples
            krow = (first + kvblock) * TILE + offset
            index = jnp.minimum(krow, length - 1)
            k = jnp.take(keys, index, axis=2).astype(jnp.float32)
            contribution = jnp.exp(q * k * 1.0e-4)
            if values is not None:
                contribution += jnp.take(values, index, axis=2).astype(jnp.float32) * 1.0e-4
            valid = (qrow < length) & (kvblock < nblocks) & (krow < length)
            return acc + jnp.where(valid[None, None, :, None], contribution, 0)

        return lax.fori_loop(0, window * samples, kv_step, accumulator)

    result = lax.fori_loop(0, samples, query_step, jnp.zeros((batch, heads, blocks, hidden), jnp.float32))
    # One output per original CUDA lane; other columns are deterministic zeros.
    result = jnp.pad(result, ((0, 0), (0, 0), (0, 0), (0, -hidden % LANES)))
    lanes = result.reshape(batch, heads, blocks, -1, LANES).sum(axis=-2)
    packed = lanes.reshape(batch, heads, blocks, LANES // TILE, TILE).swapaxes(-1, -2)
    packed = jnp.pad(packed, ((0, 0), (0, 0), (0, 0), (0, 0), (0, max(0, hidden - LANES // TILE))))
    return packed.reshape(batch, heads, blocks * TILE, -1)[:, :, :length, :hidden].astype(jnp.float16)


def _sampled_moe(jnp, lax, x, weights):
    tokens, hidden = x.shape
    length = min(hidden, SAMPLE_HIDDEN)
    active = min(length, LANES)
    groups = (length + active - 1) // active
    tail = groups * active - length
    x = jnp.pad(x[:, :length], ((0, 0), (0, tail)))
    weights = jnp.pad(weights[:, :length], ((0, 0), (0, tail)))
    route = jnp.arange(tokens * TOP_K, dtype=jnp.int32).reshape(tokens, TOP_K) % weights.shape[0]

    def step(i, acc):
        token_lane = lax.dynamic_slice_in_dim(x, i * active, active, axis=1)
        weight_lane = lax.dynamic_slice_in_dim(weights, i * active, active, axis=1)
        return acc + token_lane[:, None, :].astype(jnp.int32) * weight_lane[route].astype(jnp.int32)

    # Preserve all route work; CUDA races when multiple routes write one token.
    accum = lax.fori_loop(0, groups, step, jnp.zeros((tokens, TOP_K, active), jnp.int32))
    return (accum.astype(jnp.float32) * 1.0e-4).astype(jnp.float16)


def build_program(contract):
    """Build an unstaged, device-independent function for prevalidated operands."""
    import jax.numpy as jnp
    from jax import lax

    kernel = contract.kernel_id
    if kernel in GEMMS:
        def gemm(x, weights):
            if kernel == "gelu_gemm_fp16":
                x = _gelu(jnp, x)
            elif kernel == "rmsnorm_gemm_fp16":
                x = _rmsnorm(jnp, lax, x)
            return lax.dot_general(x, weights, (((1,), (0,)), ((), ())),
                                   precision=lax.Precision.HIGHEST, preferred_element_type=jnp.float32).astype(jnp.float16)
        return gemm
    if kernel == "embedding":
        return lambda table, indices: table[indices]
    if kernel == "gelu":
        return lambda x: _gelu(jnp, x)
    if kernel == "rmsnorm":
        return lambda x, gamma: _rmsnorm(jnp, lax, x, gamma)
    if kernel in ATTENTION_SAMPLES:
        samples, window = ATTENTION_SAMPLES[kernel]
        if kernel == "flash_attention_fwd":
            return lambda q, k, v: _sampled_attention(jnp, lax, q, k, v, samples, window)
        return lambda q, kv: _sampled_attention(jnp, lax, q, kv, None, samples, window)
    if kernel == "megamoe_fp8":
        return lambda x, weights: _sampled_moe(jnp, lax, x, weights)
    raise ValueError("unknown TPU template kernel")
