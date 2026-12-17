"""Run matched H3 layers with identical inputs. Stop before decoding a clip."""

import argparse
import hashlib
import itertools
import json
import math
import statistics
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from h3ane import paths, worker
from h3ane.__main__ import exclusive, parser, request

FLASH_TAGS = ("current", "flash")
BALANCE_TAGS = (*FLASH_TAGS, "combo")
BALANCE_ORDERS = tuple(itertools.permutations(range(3)))
TAGS = ("current", "queue", "kernel", "both")
PACKED_TAGS = ("current", "steel", "packed", "full")
# Counterbalance position and the previous variant over every four layers.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


class Complete(BaseException):
    """Leave the engine without triggering a fallback render."""


def shared_slots(worker):
    """Reuse the same ANE output storage across synchronized comparisons."""
    slots = {7216: {}, 7616: {}}
    for width in (21504, 28672):
        worker.load(7616, 5376, width)
        buffer = mx.zeros((7616, width), mx.float16)
        mx.eval(buffer)
        for rows, dest in slots.items():
            view = buffer[:rows]
            mx.eval(view)
            host = np.asarray(view)
            if (
                host.flags.owndata
                or not host.flags.c_contiguous
                or not host.flags.writeable
                or host.ctypes.data != np.asarray(buffer).ctypes.data
            ):
                raise RuntimeError("Expected shared writable ANE output views")
            dest[width] = (view, host)
    return slots


@contextmanager
def projection_times(w):
    """Observe the two joins without adding an evaluation or a barrier."""
    evaluate, predict = mx.eval, w.run
    ane, gpu = {}, {}

    def evaluated(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        if (
            len(args) == 2
            and getattr(args[0], "ndim", 0)
            and args[0].shape[-1] in (21504, 28672)
        ):
            gpu[args[0].shape[-1]] = w.now()
        return result

    def predicted(*args):
        out, stamps = predict(*args)
        ane[out.shape[-1]] = stamps
        return out, stamps

    times = {}
    with patch.object(w, "run", predicted), patch.object(mx, "eval", evaluated):
        yield times
    for name, width in [("qkv", 21504), ("fc1", 28672)]:
        begin, _, end = ane[width]
        times[name] = dict(
            ane_ms=round((end - begin) * 1000, 3),
            gpu_minus_ane_ms=round((gpu[width] - end) * 1000, 3),
        )


def measured(transformer, results, count, packed=False, flash=False, balance=False):
    if balance:
        tags = BALANCE_TAGS
    elif flash:
        tags = FLASH_TAGS
    else:
        tags = PACKED_TAGS if packed else TAGS
    expected = (13641, 7216) if flash or balance else (2541, 1344)
    slots = None

    def run(w, b, x, mod, idx, rot):
        nonlocal slots
        if x.shape != (1, expected[0], 5376) or w.split != expected[1]:
            raise ValueError(
                f"Expected {expected[0]} total and {expected[1]} ANE rows, got {x.shape} and {w.split}"
            )
        layer = len(results)
        mx.eval(x, mod, idx, rot)
        row = {}
        order = ORDERS[(layer - 1) % 4]
        if balance:
            if not w.flash_attention:
                raise RuntimeError("Expected the long attention path")
            if slots is None:
                slots = shared_slots(w)
            order = BALANCE_ORDERS[max(layer - 1, 0) % len(BALANCE_ORDERS)]
            outputs = {}
        elif flash:
            order = (0, 1) if layer % 2 else (1, 0)
        for index in order:
            w.count = 2 * layer
            if balance:
                w.split = 7616 if index == 2 else 7216
                w.slots = slots[w.split]
            if flash or balance:
                w.flash_attention = index != 0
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
            with projection_times(w) if balance else nullcontext() as timing:
                start = time.perf_counter()
                y = transformer(w, b, x, mod, idx, rot)
                mx.eval(y)
                mx.synchronize()
                ms = 1000 * (time.perf_counter() - start)
            if (flash or balance) and w.flash_calls - before != int(index != 0):
                raise RuntimeError("Requested attention kernel did not run")
            if w.count != 2 * (layer + 1):
                raise RuntimeError("Expected two accelerated projections")
            if balance:
                outputs[index] = y
            digest = hashlib.sha256(
                memoryview(mx.contiguous(y).view(mx.uint8)).cast("B")
            ).hexdigest()
            row[tags[index]] = dict(ms=round(ms, 4), sha=digest)
            if balance:
                row[tags[index]].update(timing)
            if packed:
                row[tags[index]]["fused_outputs"] = w.fused_outputs - calls
        if len({value["sha"] for tag, value in row.items() if tag != "combo"}) != 1:
            raise ValueError(f"Layer {layer} outputs differ")
        if balance:
            ref = outputs[0].astype(mx.float32)
            diff = outputs[2].astype(mx.float32) - ref
            rel = mx.sqrt(mx.sum(mx.square(diff)) / mx.sum(mx.square(ref))).item()
            if not math.isfinite(rel):
                raise ValueError("Non-finite output difference")
            row["combo"].update(rel=rel, max=mx.max(mx.abs(diff)).item())
            w.split, w.slots, w.flash_attention = 7216, slots[7216], True
            # Changing the split can change BF16 results. Only the baseline
            # output may become the input of the next comparison.
            y = outputs[0]
        print("Layer", layer, {tag: val["ms"] for tag, val in row.items()}, flush=True)
        results.append(row)
        if layer >= count:
            raise Complete()
        return y

    return run


def bench(opts, folder):
    results = []
    load = worker.load_module
    long_sequence = opts.flash or opts.balance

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
                        opts.balance,
                    ),
                )
            )
        return module

    recipe = (
        ["--seconds", "5", "--flash-attention", "--image", str(opts.image)]
        if long_sequence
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
    if opts.balance:
        runner_args += ["--dit-resident", "first:4"]
    if opts.prompt_cache:
        cache = opts.prompt_cache.resolve(strict=True)
        # Any writes made by the runner must stay in the temporary directory.
        private_cache = folder / "prompt.npz"
        private_cache.write_bytes(cache.read_bytes())
        runner_args += ["--prompt-cache", str(private_cache)]
    with ExitStack() as stack, patch.object(worker, "load_module", instrument):
        try:
            worker.main("flash_attention" if long_sequence else "auto", runner_args)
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
    mode.add_argument(
        "--balance",
        action="store_true",
        help="Compare default, Flash and Flash with 7,616 ANE rows",
    )
    cli.add_argument("--image", type=Path, help="Input image for --flash or --balance")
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
    if (opts.flash or opts.balance) != bool(opts.image):
        cli.error("Use --image together with --flash or --balance")
    if opts.balance and opts.layers % 6:
        cli.error("Use a multiple of six layers for the three-way comparison")
    if not (opts.flash or opts.balance) and opts.layers % 4:
        cli.error("Use a multiple of four layers for the four-way comparison")
    with exclusive(), tempfile.TemporaryDirectory() as temp:
        paths.check_host()
        paths.check_idle()
        if not paths.valid_assets():
            raise RuntimeError("Build h3ane assets first")
        with opts.output.open("x") as f:
            rows = bench(opts, Path(temp))
            json.dump(rows, f, indent=2)
    for tag in rows[0]:
        dt = [r[tag]["ms"] for r in rows[1:]]
        wins = sum(r[tag]["ms"] < r["current"]["ms"] for r in rows[1:])
        print(tag, "mean ms", round(statistics.mean(dt), 2), "wins vs current", wins)


if __name__ == "__main__":
    main()
