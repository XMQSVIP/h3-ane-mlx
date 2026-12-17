"""Command line for the standalone runner. Heavy dependencies stay in child processes."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from . import paths
from .build import build


def parser():
    cli = argparse.ArgumentParser(
        prog="h3ane", description="Opt-in H3 acceleration for Phosphene Free on M4."
    )
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check the installed runtime and local assets")
    sub.add_parser("build", help="Compile and verify models on this Mac")
    report = sub.add_parser("report", help="Summarize one local metrics file")
    report.add_argument("metrics", type=Path)
    render = sub.add_parser("render", help="Generate one Standard Fast video")
    render.add_argument("--prompt", required=True)
    render.add_argument("--image", type=Path, help="Optional first frame")
    render.add_argument("--seed", type=int, default=42)
    duration = render.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=int, choices=[3, 5], default=3)
    duration.add_argument(
        "--smoke", action="store_true", help="Run a 22-frame integration test"
    )
    engine = render.add_mutually_exclusive_group()
    engine.add_argument(
        "--metal-q6",
        action="store_true",
        help="Test tuned Q6 Metal kernels on the 22-frame shape",
    )
    engine.add_argument(
        "--packed-q6",
        action="store_true",
        help="Experiment with vectorized Q6 unpack and fused residuals on the 22-frame shape",
    )
    engine.add_argument(
        "--flash-attention",
        action="store_true",
        help="Experimental dense Metal attention for the 5-second, 13,641-row shape",
    )
    engine.add_argument(
        "--reuse-vae",
        action="store_true",
        help="Keep Core ML VAE models across the two five-second decode groups",
    )
    engine.add_argument(
        "--native", action="store_true", help="Disable acceleration for this run"
    )
    render.add_argument("-o", "--output", type=Path, required=True)
    return cli


def request(opts):
    if opts.reuse_vae and (opts.seconds != 5 or opts.smoke):
        raise ValueError("--reuse-vae requires --seconds 5")
    if opts.flash_attention and (opts.seconds != 5 or opts.smoke):
        raise ValueError("--flash-attention requires --seconds 5")
    if opts.packed_q6 and not opts.smoke:
        raise ValueError("--packed-q6 currently requires --smoke")
    if opts.metal_q6 and not opts.smoke:
        raise ValueError("--metal-q6 currently requires --smoke")
    output = opts.output.expanduser().absolute()
    metrics = output.with_suffix(".metrics.json")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 output")
    if not opts.prompt.strip() or opts.prompt.lstrip().startswith("-"):
        raise ValueError("Enter a nonempty prompt that does not begin with a dash")
    if not 0 <= opts.seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    for item in (output, metrics, output.with_suffix(".wav")):
        if os.path.lexists(item):
            raise FileExistsError(f"Choose a new output name. Already exists: {item}")
    frames = 22 if opts.smoke else {3: 73, 5: 124}[opts.seconds]
    args = [
        opts.prompt,
        "--dit",
        paths.DIT,
        "--compact-root",
        paths.COMPACT,
        "--text-config",
        paths.TEXT_CONFIG,
        "--seed",
        opts.seed,
        "--height",
        448,
        "--width",
        768,
        "--frames",
        frames,
        "--playback-fps",
        24,
        "--steps",
        4,
        "--lora",
        f"{paths.LORA}:1.0",
        "--sigma-subset",
        "50:0,16,33,49",
        "--memory-gb",
        10,
        "--wired-gb",
        6,
        "--low-memory",
        "auto",
        "--vae-dtype",
        "float16-mixed",
        "--metrics",
        metrics,
        "-o",
        output,
    ]
    if not opts.smoke:
        args.extend(["--chain-total-frames", opts.seconds * 24])
    if opts.image:
        image = opts.image.expanduser().resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        args.extend(["--first-frame", image])
    return output, metrics, list(map(str, args))


def render(opts):
    paths.check_host()
    paths.check_idle()
    output, metrics, args = request(opts)
    output.parent.mkdir(parents=True, exist_ok=True)

    def run(mode):
        cmd = [
            paths.PYTHON,
            "-I",
            "-B",
            "-u",
            Path(__file__).with_name("worker.py"),
            mode,
            *args,
        ]
        return subprocess.run(cmd, check=False).returncode

    mode = "metal_q6" if opts.metal_q6 else "auto"
    if opts.packed_q6:
        mode = "packed_q6"
    if opts.flash_attention:
        mode = "flash_attention"
    if opts.reuse_vae:
        mode = "reuse_vae"
    code = run("native_requested" if opts.native else mode)
    if (
        code == 86
        and not opts.native
        and not os.path.lexists(output)
        and not os.path.lexists(output.with_suffix(".wav"))
    ):
        paths.check_idle()
        print(
            "Accelerator failed before output. Retrying once with the native engine.",
            flush=True,
        )
        code = run("accelerator_retry")
    if code == 0:
        if not output.is_file() or not metrics.is_file():
            raise RuntimeError("No completed video or metrics file from H3")
        print("Metrics:", metrics)
    return code if code >= 0 else 128 - code


def summary(file):
    data = json.loads(file.read_text())
    info = data.get("h3ane", {})
    settings = data.get("settings", {})
    done = data.get("status") == "done"
    return dict(
        status=data.get("status"),
        seconds=data.get("total_seconds"),
        frames=data.get("delivered_frames"),
        fps=settings.get("playback_fps"),
        mode=settings.get("media_mode"),
        denoising=done
        and info.get("dit") == "ane_gpu"
        and info.get("projections") == 300,
        decoding=done and info.get("vae") == "ane_gpu" and info.get("vae_calls", 0) > 0,
        h3ane=info,
    )


def doctor():
    paths.check_host()
    probe = 'import mlx.core as mx,json;print(json.dumps([mx.__version__,mx.device_info()["device_name"]]))'
    mlx, device = json.loads(
        subprocess.check_output([paths.PYTHON, "-I", "-B", "-c", probe])
    )
    compatible = mlx == "0.32.5" and device == "Apple M4"
    valid = paths.valid_assets()
    print(
        json.dumps(
            dict(
                phosphene=paths.VERSION,
                mlx=mlx,
                device=device,
                compatible=compatible,
                assets=str(paths.ASSETS),
                assets_ready=valid,
            ),
            indent=2,
        )
    )
    return 0 if compatible and valid else 1


@contextmanager
def exclusive():
    import fcntl

    paths.BASE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (paths.BASE / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another h3ane build or render is active.") from exc
        yield


def main(argv=None):
    opts = parser().parse_args(argv)
    try:
        if opts.command == "report":
            print(json.dumps(summary(opts.metrics), ensure_ascii=False, indent=2))
        elif opts.command == "doctor":
            return doctor()
        else:
            with exclusive():
                if opts.command == "build":
                    build()
                else:
                    return render(opts)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"h3ane: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
