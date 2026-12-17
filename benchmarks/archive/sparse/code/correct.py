"""Evaluate a low-cost estimate of contributions skipped in the masked kernel."""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from h3ane import paths
from h3ane.__main__ import exclusive

from adaptive import dense, length, masked, nk, nq
from adaptive import evaluate as masked_eval


def corrected(q, k, v, threshold):
    h = q.shape[1]
    qa = q[0, :, :-9].reshape(h, nq - 1, 64, 128).mean(axis=2).astype(mx.float32)
    ka = k[0, :, :-9].reshape(h, nk - 1, 16, 128).mean(axis=2).astype(mx.float32)
    p = mx.softmax((qa @ ka.swapaxes(-1, -2)) * (128**-0.5), axis=-1, precise=True)
    protected = (mx.arange(nq - 1)[:, None] < 19) | (mx.arange(nk - 1)[None, :] < 76)
    use = (p >= threshold) | protected
    mask = mx.pad(use.astype(mx.uint8), [(0, 0), (0, 1), (0, 1)], constant_values=1)
    missed = mx.where(use, 0, p)
    va = v[0, :, :-9].reshape(h, nk - 1, 16, 128).mean(axis=2).astype(mx.float32)
    coarse = (missed @ va).transpose(1, 0, 2)[:, None, :, :]
    mass = mx.sum(missed, axis=-1, keepdims=True).transpose(1, 0, 2)[:, None, :, :]
    result = masked(
        inputs=[q, k, v, mask],
        template=[("BQ", 64), ("BK", 16), ("L", length), ("H", h)],
        grid=(nq * 256, h, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, length, h, 128)],
        output_dtypes=[mx.bfloat16],
    )[0]
    high = result[0, :-9].reshape(nq - 1, 64, h, 128).astype(mx.float32)
    final = (
        (high * (1 - mass) + coarse).astype(mx.bfloat16).reshape(1, length - 9, h, 128)
    )
    return mx.concatenate([final, result[:, -9:]], axis=1)


def checks(layer):
    data = mx.load(str(Path(sys.argv[1]) / f"layer{layer}.safetensors"))
    q, k, v = [data[t] for t in ("q", "k", "v")]
    target = data["out"].transpose(0, 2, 1, 3)
    mx.eval(q, k, v, target)
    rows = []

    def trial(label, check):
        mx.synchronize()
        start = time.perf_counter()
        if label == "dense":
            out = dense(q, k, v)
        elif label == "mask":
            out = masked_eval(q, k, v, 1e-5)[0]
        else:
            out = corrected(q, k, v, 1e-5)
        mx.eval(out)
        mx.synchronize()
        s = time.perf_counter() - start
        row = dict(layer=layer, method=label, seconds=s)
        if check:
            assert mx.array_equal(out[:, :1216], target[:, :1216]).item()
            assert mx.array_equal(out[:, -9:], target[:, -9:]).item()
            ref = target.astype(mx.float32)
            e = mx.sum((ref - out.astype(mx.float32)) ** 2, axis=(0, 1, 3))
            a = mx.sum(ref**2, axis=(0, 1, 3))
            rel = mx.sqrt(e / a)
            row.update(
                relative=mx.sqrt(mx.sum(e) / mx.sum(a)).item(),
                max_head=mx.max(rel).item(),
                over=int(mx.sum(rel > 0.01).item()),
            )
            print(row, flush=True)
        rows.append(row)
        Path(f"correct_{layer}.json").write_text(json.dumps(rows, indent=2))

    tags = ["dense", "mask", "correct"]
    for tag in tags:
        trial(tag, True)
    for i in range(3):
        for tag in tags[i:] + tags[:i]:
            trial(tag, False)
    print(
        "means",
        layer,
        [
            statistics.mean(r["seconds"] for r in rows[3:] if r["method"] == t)
            for t in tags
        ],
        flush=True,
    )


if __name__ == "__main__":
    with exclusive():
        paths.check_host()
        mx.set_memory_limit(5 << 30)
        mx.set_cache_limit(512 << 20)
        for layer in [0, 1, 3]:
            paths.check_idle()
            checks(layer)
            mx.clear_cache()
