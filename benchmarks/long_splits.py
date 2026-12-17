"""Compare long-sequence projection splits on the first H3 layer.

Use the engine Python. Optional local files qkv.safetensors and fc1.safetensors
hold pre-projection input x. Without them the probe uses synthetic activations.
"""

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.metal_probe import check, model
from h3ane.__main__ import exclusive, paths
from h3ane.native import Worker

choices = (6864, 7216, 7616)


def one(tag, layer, folder):
    if folder:
        x = mx.load(str(folder / (tag + ".safetensors")))["x"]
    else:
        x = mx.random.normal((1, 13641, 5376)).astype(mx.bfloat16)
    assert x.shape == (1, 13641, 5376)
    mx.eval(x)
    w = Worker(13641, 7216)
    n = layer.base.weight.shape[0]
    # Every projection completes before we reuse this shared output buffer.
    # Allocate once, then take views for each supported split.
    a = mx.zeros((max(choices), n), mx.float16)
    mx.eval(a)
    host = np.asarray(a)
    assert host.flags.writeable and not host.flags.owndata and host.flags.c_contiguous
    for m in choices:
        w.load(m, 5376, n)
    evaluate = mx.eval
    infer = w.run

    def probe(*args, **kw):
        val = evaluate(*args, **kw)
        if len(args) == 2 and args[0].shape[-1] == n:
            stats["gpu_end"] = w.now()
        return val

    def pred(*args):
        head, t = infer(*args)
        stats.update(ane_ms=(t[2] - t[0]) * 1e3, ane_end=t[2])
        return head, t

    def run(m):
        nonlocal stats
        stats = {}
        w.split = m
        w.slots[n] = (a[:m], host[:m])
        mx.eval(w.slots[n][0])
        mx.synchronize()
        with patch.object(w, "run", pred), patch.object(mx, "eval", probe):
            t = time.perf_counter()
            out = w.project(layer, x, m, activate=tag == "fc1")
            mx.eval(out)
            mx.synchronize()
            ms = (time.perf_counter() - t) * 1e3
        return out, dict(
            ms=round(ms, 3),
            gap=round((stats["gpu_end"] - stats["ane_end"]) * 1e3, 3),
            ane_ms=round(stats["ane_ms"], 3),
        )

    stats = {}
    try:
        ref, _ = run(7216)
        errors = {}
        for m in (6864, 7616):
            y, _ = run(m)
            delta = y.astype(mx.float32) - ref.astype(mx.float32)
            errors[m] = [
                mx.sum(y.view(mx.uint16) != ref.view(mx.uint16)).item(),
                mx.sqrt(
                    mx.sum(delta * delta) / mx.sum(ref.astype(mx.float32) ** 2)
                ).item(),
            ]
            del y, delta
        print(tag, "error", errors)
        del ref
        results = []
        idx = 1
        # Replay a controller using the previous selected run only. The other
        # measurements are for comparison, never for choosing the next split.
        for order in itertools.permutations(choices):
            r = {}
            for m in order:
                y, r[m] = run(m)
                del y
            picked = choices[idx]
            gap = r[picked]["gap"]
            results.append(dict(dynamic=picked, samples=r))
            if gap > 30 and idx < 2:
                idx += 1
            if gap < -30 and idx > 0:
                idx -= 1
            print(tag, picked, r, flush=True)
        for m in (*choices, "dynamic"):
            print(
                tag,
                m,
                statistics.mean(
                    r["samples"][m if m != "dynamic" else r["dynamic"]]["ms"]
                    for r in results
                ),
            )
        return dict(errors=errors, rounds=results)
    finally:
        w.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    with exclusive():
        check()
        if not paths.valid_assets():
            raise RuntimeError("Build the local ANE assets before benchmarking")
        mx.random.seed(42)
        with opts.output.open("x") as f:
            net = model()
            try:
                z = net.blocks[0]
                results = {}
                for tag, layer in [("qkv", z.attn.qkv_proj), ("fc1", z.mlp.fc1)]:
                    results[tag] = one(tag, layer, opts.inputs)
                    mx.clear_cache()
                json.dump(results, f, indent=2)
            finally:
                mx.synchronize()
                net.streamer.release(0)
                net.streamer.close()
                mx.clear_streams()


if __name__ == "__main__":
    main()
