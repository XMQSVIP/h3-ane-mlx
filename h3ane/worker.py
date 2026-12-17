"""Run in the engine's isolated Python environment. No persistent launcher edits."""

import importlib.util
import os
import sys
from pathlib import Path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(mode, args):
    # Import just this package. A wheel may live alongside libraries built for a
    # different Python ABI than the engine's bundled interpreter.
    load_module("h3ane", Path(__file__).resolve().with_name("__init__.py"))
    from h3ane import paths
    from h3ane.entry import AccelerationError, bind, message

    os.environ["PATH"] = str(paths.BIN) + os.pathsep + os.environ.get("PATH", "")
    os.environ["H3_VAE_BATCH"] = "1"
    os.chdir(paths.ENGINE)
    compact = load_module("h3ane_compact", paths.LAUNCHER)
    options, _ = compact.parse(
        [
            "--engine",
            str(paths.ENGINE),
            "--encoder-dir",
            str(paths.TEXT),
            "--",
            str(paths.RUNNER),
        ]
    )
    encoder, _ = compact.install(options)
    sys.argv = [str(paths.RUNNER), *args]
    runner = load_module("generate_staged", paths.RUNNER)
    runner.MiniMaxH3TextEncoder = encoder
    if mode in ("auto", "metal_q6", "packed_q6", "flash_attention", "reuse_vae"):
        bind(runner, variant=mode)
    else:
        bind(runner, mode)
    try:
        return int(runner.main() or 0)
    except AccelerationError as exc:
        message(dict(status="acceleration_failed", error=str(exc)[:190]))
        return 86


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
