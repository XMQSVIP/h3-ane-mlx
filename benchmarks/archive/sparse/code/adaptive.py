"""Test-only. Compare a masked Metal attention kernel with full attention on captured Q/K/V."""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from h3ane import flash, paths
from h3ane.__main__ import exclusive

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


def test(layer):
    data = mx.load(str(Path(sys.argv[1]) / f"layer{layer}.safetensors"))
    q, k, v = [data[t] for t in ("q", "k", "v")]
    expected = data["out"].transpose(0, 2, 1, 3)
    h = q.shape[1]
    assert q.shape == (1, h, length, 128) and length % 64 == length % 16 == 9
    mx.eval(q, k, v, expected)
    rows = []

    def trial(label, check):
        mx.synchronize()
        t = time.perf_counter()
        if label < 0:
            y = dense(q, k, v)
            mask = None
        else:
            y, mask = evaluate(q, k, v, label)
        mx.eval(y)
        mx.synchronize()
        sec = time.perf_counter() - t
        r = dict(layer=layer, heads=h, threshold=label, seconds=sec)
        if check:
            if label <= 0:
                assert mx.array_equal(y, expected).item()
            assert mx.array_equal(y[:, :1216], expected[:, :1216]).item()
            if mask is not None:
                assert mx.all(mask[:, :, :76] == 1).item()
            x = expected.astype(mx.float32)
            err = mx.sum((x - y.astype(mx.float32)) ** 2, axis=(0, 1, 3))
            den = mx.sum(x**2, axis=(0, 1, 3))
            rel = np.asarray(mx.sqrt(err / den))
            r.update(
                skip=1 - mx.mean(mask.astype(mx.float32)).item()
                if mask is not None
                else 0,
                relative=mx.sqrt(mx.sum(err) / mx.sum(den)).item(),
                max_head=float(rel.max()),
                heads_over_1pct=int(sum(rel > 0.01)),
            )
            assert np.isfinite(rel).all()
        print(r, flush=True)
        rows.append(r)
        Path(f"adaptive_{layer}.json").write_text(json.dumps(rows, indent=2))

    for label in [-1, 0, 0.00001, 0.0001]:
        trial(label, True)
    for order in [[-1, 0.00001, 0.0001], [0.0001, -1, 0.00001], [0.00001, 0.0001, -1]]:
        for label in order:
            trial(label, False)
    for label in [-1, 0.00001, 0.0001]:
        print(
            "mean",
            label,
            statistics.mean(a["seconds"] for a in rows[4:] if a["threshold"] == label),
            flush=True,
        )


if __name__ == "__main__":
    with exclusive():
        paths.check_host()
        paths.check_idle()
        mx.set_memory_limit(5 << 30)
        mx.set_cache_limit(512 << 20)
        for layer in (0, 1, 3):
            paths.check_idle()
            test(layer)
            mx.clear_cache()
