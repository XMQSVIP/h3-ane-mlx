"""Optional GPU regression check for ragged rows and odd ranks. No H3 weights."""

from types import SimpleNamespace

import mlx.core as mx
from mlx import nn

from h3ane import paths
from h3ane.__main__ import exclusive
from h3ane.attention import row
from h3ane.native import Worker
from h3ane.packed import project


def same_bits(result, reference, label):
    changed = mx.sum(result.view(mx.uint16) != reference.view(mx.uint16)).item()
    if changed:
        raise AssertionError(f"{label}: {changed} BF16 words differ")


def check():
    if (
        not __debug__
        or mx.__version__ != "0.32.5"
        or mx.device_info()["device_name"] != "Apple M4"
    ):
        raise RuntimeError("Requires Apple M4 with MLX 0.32.5 and checks enabled")
    mx.random.seed(42)

    def sample(*shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    m, k, n = 2541, 7168, 5376
    base = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=6)
    base.scales = base.scales.astype(mx.bfloat16)
    base.biases = base.biases.astype(mx.bfloat16)
    x = sample(1, m, k)
    skip = sample(1, m, n)
    gate = sample(3, n)
    indices = mx.arange(m, dtype=mx.int32) % 3
    y = base(x)
    same_bits(project(base, x), y, "base")
    print("matched base Q6 output")
    # Exercise the same dispatch guard without loading any ANE assets.
    state = SimpleNamespace(fuse_adapter=True, q6_calls=0, fused_outputs=0)
    for rank in (1, 7, 16, 31, 32, 33, 62):
        a = sample(rank, k)
        b = sample(n, rank)
        layer = SimpleNamespace(base=base, lora_a=[a], lora_b=[b], lora_scales=[1.0])
        fused = Worker.packed_residual(state, layer, x, skip, indices, gate)
        if rank > 32:
            if fused is not None:
                raise AssertionError("expected fallback for large adapter")
            print("verified fallback at rank", rank)
            continue
        reference = row(skip, indices, gate, y + (x @ a.T) @ b.T, True)
        same_bits(fused, reference, f"rank {rank}")
        print("matched residual at rank", rank)
    assert state.q6_calls == state.fused_outputs == 5


if __name__ == "__main__":
    with exclusive():
        paths.check_idle()
        check()
