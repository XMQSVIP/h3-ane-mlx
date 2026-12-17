"""Run matched H3 layers with identical inputs. Stop before decoding a clip."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from h3ane import paths, worker
from h3ane.__main__ import exclusive, parser, request

FLASH_TAGS = ("current", "flash")
TAGS = ("current", "queue", "kernel", "both")
PACKED_TAGS = ("current", "steel", "packed", "full")
# Counterbalance position and the previous variant over every four layers.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


class Complete(BaseException):
    """Leave the engine without triggering a fallback render."""


def measured(transformer, results, count, packed=False, flash=False):
    tags = FLASH_TAGS if flash else PACKED_TAGS if packed else TAGS
    expected = (13641, 7216) if flash else (2541, 1344)

    def run(w, b, x, mod, idx, rot):
        if x.shape != (1, expected[0], 5376) or w.split != expected[1]:
            raise ValueError(
                f"Expected {expected[0]} total and {expected[1]} ANE rows, got {x.shape} and {w.split}"
            )
        layer = len(results)
        mx.eval(x, mod, idx, rot)
        row = {}
        order = ORDERS[(layer - 1) % 4]
        if flash:
            order = (0, 1) if layer % 2 else (1, 0)
        for index in order:
            w.count = 2 * layer
            if flash:
                w.flash_attention = index == 1
                before = w.flash_calls
            elif packed:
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
            if flash and w.flash_calls - before != index:
                raise RuntimeError("Requested attention kernel did not run")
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

            def stop_on_fallback(*args, **kwargs):
                raise RuntimeError(
                    "No eligible accelerated layer. Stopping the benchmark before native rendering."
                )

            # This process is a probe. Never turn an unsupported shape or
            # a low memory fallback into an unintended full video generation.
            stack.enter_context(
                patch.object(runtime.dit.TransformerBlock, "__call__", stop_on_fallback)
            )
            stack.enter_context(
                patch.object(
                    runtime,
                    "transformer",
                    measured(
                        runtime.transformer,
                        results,
                        opts.layers,
                        opts.packed,
                        opts.flash,
                    ),
                )
            )
        return module

    recipe = (
        ["--seconds", "5", "--flash-attention", "--image", str(opts.image)]
        if opts.flash
        else ["--smoke"]
    )
    args = parser().parse_args(
        [
            "render",
            "--prompt",
            opts.prompt,
            "--seed",
            str(opts.seed),
            *recipe,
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
    with ExitStack() as stack, patch.object(worker, "load_module", instrument):
        try:
            worker.main("flash_attention" if opts.flash else "auto", runner_args)
        except Complete:
            return results
    raise RuntimeError("The accelerator did not reach the requested layer")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--flash",
        action="store_true",
        help="Compare dense attention on the long image-to-video shape",
    )
    cli.add_argument("--image", type=Path, help="Input image for --flash")
    mode.add_argument(
        "--packed",
        action="store_true",
        help="Compare current, Steel, vectorized unpack, and fused residuals",
    )
    cli.add_argument("--prompt", required=True)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument(
        "--prompt-cache", type=Path, help="Optional matching, trusted H3 prompt cache"
    )
    cli.add_argument("--layers", type=int, choices=range(2, 49, 2), default=12)
    cli.add_argument("--output", required=True, type=Path)
    opts = cli.parse_args()
    if opts.flash != bool(opts.image):
        cli.error("--flash and --image must be used together")
    if not opts.flash and opts.layers % 4:
        cli.error("Use a multiple of four layers for the four-way comparison")
    with exclusive(), tempfile.TemporaryDirectory() as temp:
        paths.check_host()
        paths.check_idle()
        if not paths.valid_assets():
            raise RuntimeError("Build h3ane assets first")
        with opts.output.open("x") as f:
            rows = bench(opts, Path(temp))
            json.dump(rows, f, indent=2)
    tags = FLASH_TAGS if opts.flash else PACKED_TAGS if opts.packed else TAGS
    for tag in tags:
        dt = [r[tag]["ms"] for r in rows[1:]]
        wins = sum(r[tag]["ms"] < r["current"]["ms"] for r in rows[1:])
        print(tag, "mean ms", round(statistics.mean(dt), 2), "wins vs current", wins)


if __name__ == "__main__":
    main()
