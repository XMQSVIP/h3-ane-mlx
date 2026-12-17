"""Run matched H3 layers in four configurations. Stop before decoding a clip."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from h3ane import paths, worker
from h3ane.__main__ import exclusive, parser, request

TAGS = ("current", "queue", "kernel", "both")
PACKED_TAGS = ("current", "steel", "packed", "full")
# Counterbalance position and the previous variant over every four layers.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


class Complete(BaseException):
    """Leave the engine without triggering a fallback render."""


def measured(transformer, results, count, packed=False):
    tags = PACKED_TAGS if packed else TAGS

    def run(w, b, x, mod, idx, rot):
        if x.shape != (1, 2541, 5376) or w.split != 1344:
            raise ValueError(
                f"Expected 2,541 total and 1,344 ANE rows, got {x.shape} and {w.split}"
            )
        layer = len(results)
        mx.eval(x, mod, idx, rot)
        row = {}
        for index in ORDERS[(layer - 1) % 4]:
            w.count = 2 * layer
            if packed:
                w.metal_q6 = w.defer_join = index != 0
                w.packed_q6 = index in (2, 3)
                w.fuse_adapter = index == 3
            else:
                w.metal_q6 = index in (2, 3)
                w.defer_join = index in (1, 3)
            calls = w.fused_outputs
            mx.synchronize()
            start = time.perf_counter()
            y = transformer(w, b, x, mod, idx, rot)
            mx.eval(y)
            mx.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            digest = hashlib.sha256(
                memoryview(mx.contiguous(y).view(mx.uint8)).cast("B")
            ).hexdigest()
            row[tags[index]] = dict(ms=round(ms, 4), sha=digest)
            if packed:
                row[tags[index]]["fused_outputs"] = w.fused_outputs - calls
        if len({d["sha"] for d in row.values()}) != 1:
            raise ValueError(f"Layer {layer} outputs differ")
        print("Layer", layer, {tag: val["ms"] for tag, val in row.items()}, flush=True)
        results.append(row)
        if layer >= count:
            raise Complete()
        return y

    return run


def bench(opts, folder):
    results = []
    load = worker.load_module

    def instrument(name, path):
        module = load(name, path)
        if name == "generate_staged":
            from h3ane import runtime

            runtime.transformer = measured(
                runtime.transformer, results, opts.layers, opts.packed
            )
        return module

    args = parser().parse_args(
        [
            "render",
            "--prompt",
            opts.prompt,
            "--seed",
            str(opts.seed),
            "--smoke",
            "-o",
            str(folder / "temp.mp4"),
        ]
    )
    runner_args = request(args)[2]
    if opts.prompt_cache:
        cache = opts.prompt_cache.resolve(strict=True)
        # Any writes made by the runner must stay in the temporary directory.
        private_cache = folder / "prompt.npz"
        private_cache.write_bytes(cache.read_bytes())
        runner_args += ["--prompt-cache", str(private_cache)]
    with patch.object(worker, "load_module", instrument):
        try:
            worker.main("auto", runner_args)
        except Complete:
            return results
    raise RuntimeError("The accelerator did not reach the requested layer")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--packed",
        action="store_true",
        help="Compare current, Steel, vectorized unpack, and fused residuals",
    )
    cli.add_argument("--prompt", required=True)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument(
        "--prompt-cache", type=Path, help="Optional matching, trusted H3 prompt cache"
    )
    cli.add_argument("--layers", type=int, choices=range(4, 49, 4), default=12)
    cli.add_argument("--output", required=True, type=Path)
    opts = cli.parse_args()
    with exclusive(), tempfile.TemporaryDirectory() as temp:
        paths.check_host()
        paths.check_idle()
        if not paths.valid_assets():
            raise RuntimeError("Build h3ane assets first")
        with opts.output.open("x") as f:
            rows = bench(opts, Path(temp))
            json.dump(rows, f, indent=2)
    for tag in PACKED_TAGS if opts.packed else TAGS:
        dt = [r[tag]["ms"] for r in rows[1:]]
        wins = sum(r[tag]["ms"] < r["current"]["ms"] for r in rows[1:])
        print(tag, "mean ms", round(statistics.mean(dt), 2), "wins vs current", wins)


if __name__ == "__main__":
    main()
