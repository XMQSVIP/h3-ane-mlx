"""Compare five attention policies on exactly the same queries, keys and values."""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from h3ane import paths
from h3ane.__main__ import exclusive

import heads
import tiles

MODES = ("mlx", "flash", "uniform", "strict", "normal")


def trial(mode, q, k, v):
    if mode == "mlx":
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5)
        return mx.contiguous(a.transpose(0, 2, 1, 3))
    if mode == "flash":
        return tiles.dense(q, k, v)
    if mode == "uniform":
        return tiles.evaluate(q, k, v, 1e-5)[0]
    return heads.run(q, k, v, 0.003 if mode == "strict" else 0.005)[0]


def bench(layer, folder):
    paths.check_idle()
    data = mx.load(str(folder / f"layer{layer}.safetensors"))
    q, k, v = [data[t] for t in ("q", "k", "v")]
    ref = data["out"].transpose(0, 2, 1, 3)
    mx.eval(q, k, v, ref)
    stats = []
    for round_no in range(6):
        order = [(offset + max(0, round_no - 1)) % 5 for offset in (0, 1, 4, 2, 3)]
        for j in order:
            mode = MODES[j]
            mx.synchronize()
            start = time.perf_counter()
            y = trial(mode, q, k, v)
            mx.eval(y)
            mx.synchronize()
            dt = time.perf_counter() - start
            row = dict(
                layer=layer, heads=q.shape[1], iteration=round_no, mode=mode, seconds=dt
            )
            if round_no == 0:
                if mode in ("mlx", "flash"):
                    assert mx.array_equal(y, ref).item()
                assert mx.array_equal(y[:, :1216], ref[:, :1216]).item()
                x = ref.astype(mx.float32)
                num = mx.sum(mx.square(x - y.astype(mx.float32)), axis=(0, 1, 3))
                den = mx.sum(mx.square(x), axis=(0, 1, 3))
                rel = mx.sqrt(num / den)
                row.update(
                    rel=mx.sqrt(mx.sum(num) / mx.sum(den)).item(),
                    worst_head=mx.max(rel).item(),
                    over_1pct=int(mx.sum(rel > 0.01).item()),
                )
                assert np.isfinite(row["rel"])
                del x, num, den, rel
            stats.append(row)
            del y
        print(
            layer,
            round_no,
            [(r["mode"], round(r["seconds"], 4)) for r in stats[-5:]],
            flush=True,
        )
        Path(f"paired_{layer}.json").write_text(json.dumps(stats, indent=1))
    for m in MODES:
        ms = [a["seconds"] for a in stats if a["iteration"] and a["mode"] == m]
        print("mean", layer, m, statistics.mean(ms), flush=True)


if __name__ == "__main__":
    with exclusive():
        paths.check_host()
        paths.check_idle()
        mx.set_memory_limit(6 << 30)
        mx.set_cache_limit(512 << 20)
        for i in (0, 1, 3):
            bench(i, Path(sys.argv[1]))
            mx.clear_cache()
