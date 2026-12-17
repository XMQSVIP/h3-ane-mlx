"""Test-only. Compare a masked Metal attention kernel with full attention on captured Q/K/V."""

import mlx.core as mx
from h3ane import flash

length = 13641
nq = (length + 63) // 64
nk = (length + 15) // 16
source = flash.SOURCE.replace(
    "for(uint off=0; off<L; off+=BK){",
    """for(uint off=0; off<L; off+=BK){
        const uint cell=(h*((L+BQ-1)/BQ)+threadgroup_position_in_grid.x)*((L+BK-1)/BK)+(off/BK);
        if (mask[cell]==0) continue;""",
)
assert source != flash.SOURCE
masked = mx.fast.metal_kernel(
    name="h3_attn_probe_mask",
    header=flash.HEADER,
    source=source,
    input_names=["q", "k", "v", "mask"],
    output_names=["out"],
    ensure_row_contiguous=True,
    compile_options={"math_mode": "safe"},
)


def dense(q, k, v):
    h = q.shape[1]
    return flash._kernel()(
        inputs=[q, k, v],
        template=[("BQ", 64), ("BK", 16), ("L", length), ("H", h)],
        grid=(nq * 256, h, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, length, h, 128)],
        output_dtypes=[mx.bfloat16],
    )[0]


def evaluate(q, k, v, threshold):
    h = q.shape[1]
    # Aligned prefix incl. complete conditioning. Keep all partial boundary tiles.
    qa = q[0, :, :-9].reshape(h, nq - 1, 64, 128).mean(axis=2).astype(mx.float32)
    ka = k[0, :, :-9].reshape(h, nk - 1, 16, 128).mean(axis=2).astype(mx.float32)
    p = mx.softmax((qa @ ka.swapaxes(-1, -2)) * (128**-0.5), axis=-1, precise=True)
    protected = (mx.arange(nq - 1)[:, None] < 19) | (mx.arange(nk - 1)[None, :] < 76)
    mask = mx.pad(
        ((p >= threshold) | protected).astype(mx.uint8),
        [(0, 0), (0, 1), (0, 1)],
        constant_values=1,
    )
    result = masked(
        inputs=[q, k, v, mask],
        template=[("BQ", 64), ("BK", 16), ("L", length), ("H", h)],
        grid=(nq * 256, h, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, length, h, 128)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return result, mask
