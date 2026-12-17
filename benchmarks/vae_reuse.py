"""Replay saved Standard 5 s Stage-A inputs in one process; never rerun the denoiser."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from h3ane import paths
from h3ane.__main__ import exclusive
from h3ane.vae_cache import MIN_AVAILABLE_GIB, model_session


def validate(meta, arrays):
    dims = (
        meta["frames"],
        meta["latent_frames"],
        meta["latent_h"],
        meta["latent_w"],
        tuple(meta["patch"]),
    )
    if dims != (124, 37, 28, 48, (1, 2, 2)) or arrays["video_rows"].shape != (
        12432,
        96,
    ):
        raise ValueError("Expected a single Standard 768x448, 124-frame Stage-A cache.")


def replay(opts):
    import mlx.core as mx

    sys.path[:0] = [str(paths.ENGINE), str(paths.ENGINE / "scripts")]
    os.environ.update(H3_VAE_BATCH="8", H3_VAE_DTYPE="float16-mixed")
    os.environ.pop("H3_VAE_DECODE_WHOLE", None)
    import generate_staged as runner
    from minimax_h3_mlx.memory_plan import machine_memory
    from minimax_h3_mlx.stage_cache import load_stage_a
    from minimax_h3_mlx.vae_stream import load_compact_video_vae_streamed
    from minimax_h3_mlx.video_vae import set_conv_time_chunk

    from h3ane.decode import grouped

    mx.set_memory_limit(10 << 30)
    mx.set_wired_limit(6 << 30)
    mx.set_cache_limit(512 << 20)
    set_conv_time_chunk(5)
    if (
        opts.mode == "retained"
        and machine_memory()["available_gib"] < MIN_AVAILABLE_GIB
    ):
        raise RuntimeError("Not enough available memory for the retained-model test")
    results = []
    baselines = {}
    with model_session(retain=opts.mode == "retained") as models:
        for iteration in range(opts.repeat):
            for index, source in enumerate(opts.cache):
                paths.check_idle()
                if not paths.valid_assets():
                    raise RuntimeError(
                        "Resource identity changed, stop before reusing models"
                    )
                meta, arrays = load_stage_a(source)
                validate(meta, arrays)
                rows = mx.array(arrays["video_rows"])
                mx.eval(rows)
                runner.release()
                mx.reset_peak_memory()
                before = (models.loads, models.hits)
                start = time.perf_counter()
                model, stream = load_compact_video_vae_streamed(paths.VAE)
                try:
                    with grouped(
                        7 if opts.mode == "single" else 4, models=models
                    ) as events:
                        frames = runner.decode_video(
                            model, rows, 124, 37, 28, 48, (1, 2, 2)
                        )
                        mx.synchronize()
                    info = stream.summary()
                finally:
                    stream.close()
                elapsed = time.perf_counter() - start
                calls = sum(len(e["ane_windows"]) for e in events)
                assert calls == 1764 and frames.shape == (124, 448, 768, 3)
                digest = hashlib.sha256(frames[:120].tobytes()).hexdigest()
                if baselines.setdefault(index, digest) != digest:
                    raise RuntimeError("RGB output changed on repeat")
                row = dict(
                    input_index=index,
                    iteration=iteration + 1,
                    seconds=elapsed,
                    loads=models.loads - before[0],
                    hits=models.hits - before[1],
                    calls=calls,
                    peak_mlx_gib=mx.get_peak_memory() / 2**30,
                    groups=[e["segments"] for e in events if e["layer"] == 0],
                    weights=info,
                    rgb_sha256=digest,
                )
                print(json.dumps(row), flush=True)
                results.append(row)
                del model, stream, rows, arrays, frames
                runner.release()
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "cache",
        type=Path,
        nargs="+",
        help="Local H3 Stage-A .npz files in decode order",
    )
    cli.add_argument("--mode", choices=["stream", "single", "retained"], required=True)
    cli.add_argument("--repeat", type=int, default=1)
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    if opts.repeat < 1:
        cli.error("--repeat must be positive")
    with exclusive():
        paths.check_host()
        paths.check_idle()
        if opts.output.exists():
            raise FileExistsError(opts.output)
        results = replay(opts)
        with opts.output.open("x") as out:
            json.dump(dict(mode=opts.mode, runs=results), out, indent=2)


if __name__ == "__main__":
    main()
