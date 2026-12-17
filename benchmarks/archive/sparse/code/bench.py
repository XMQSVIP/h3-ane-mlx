# ruff: noqa: E402
# Load the local engine only after setting its module path and decode defaults.
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from h3ane import paths
from h3ane.__main__ import exclusive

folder = Path(__file__).resolve().parent
dist = paths.HOME / "local/xiandao-h3"
sample = Path.home() / "Library/Caches/h3-history/H3-deploy-20261217/sample1"
sys.path[:0] = [str(dist), str(paths.ENGINE), str(paths.ENGINE / "scripts")]
os.environ.update(H3_VAE_DTYPE="float16-mixed", H3_VAE_BATCH="1")
os.environ.pop("H3_VAE_DECODE_WHOLE", None)
import generate_staged as runner
import mlx.core as mx
import numpy as np
from minimax_h3_mlx.stage_cache import load_stage_a
from minimax_h3_mlx.vae_stream import load_compact_video_vae_streamed
from minimax_h3_mlx.video_vae import set_conv_time_chunk
from PIL import Image
from xd_h3 import entry, runtime

from dynamic import dynamic


def sw():
    return int(
        re.search(
            r"Swapouts:\s+(\d+)", subprocess.check_output(["vm_stat"], text=True)
        )[1]
    )


def run(name, batch, tiles):
    assert (batch, tiles) in [(-1, 0), (0, 7), (1, 7)]
    paths.check_host()
    paths.check_idle()
    dest = folder / (name + ".json")
    assert not dest.exists()
    d = json.loads((sample / "Z.json").read_text())
    s = d["settings"]
    assert d["status"] == "done" and entry.guard(s) is None
    meta, arr = load_stage_a(sample / "Z.npz")
    assert d["stage_a_cache"]["digests"] == meta["digests"] and meta["frames"] == 22
    rgb = np.stack(
        [
            np.asarray(Image.open(p).convert("RGB"))
            for p in sorted((sample / "Z-source").glob("*.png"))
        ]
    )
    mx.set_memory_limit(10 << 30)
    mx.set_wired_limit(6 << 30)
    mx.set_cache_limit(512 << 20)
    set_conv_time_chunk(s["vae_encode_chunk"])
    rows = mx.array(arr["video_rows"])
    mx.eval(rows)
    runner.release()
    mx.reset_peak_memory()
    start_swap = sw()
    events = []
    receipt = {}
    start = time.time()
    t = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if batch < 0:
            pass
        elif batch:
            events = stack.enter_context(dynamic(batch, tiles))
        else:
            orig = runtime.grouped

            @contextlib.contextmanager
            def collect(n):
                with orig(n) as ev:
                    yield ev
                events.extend(ev)

            stack.enter_context(patch.object(runtime, "grouped", collect))
            stack.enter_context(
                runtime.session(runner, SimpleNamespace(data={"settings": s}), receipt)
            )
        model, stream = load_compact_video_vae_streamed(entry.VAE)
        if batch > 0:
            model.decode_batch = 8
        try:
            frames = runner.decode_video(
                model,
                rows,
                meta["frames"],
                meta["latent_frames"],
                meta["latent_h"],
                meta["latent_w"],
                tuple(meta["patch"]),
            )
            mx.synchronize()
            info = stream.summary()
        finally:
            stream.close()
    dt = time.perf_counter() - t
    end = time.time()
    assert len(events) == (0 if batch < 0 else 36) and frames.shape == rgb.shape == (
        22,
        448,
        768,
        3,
    )
    if not batch:
        assert receipt["vae"] == "ane_gpu" and receipt["vae_calls"] == 252
    diff = np.abs(frames.astype(np.int16) - rgb)
    mse = np.mean(diff.astype(np.float64) ** 2)
    out = dict(
        name=name,
        start=start,
        end=end,
        batch=batch,
        tiles=tiles,
        seconds=dt,
        init=events[0].get("init", 0) if events else 0,
        swapouts=sw() - start_swap,
        peak=mx.get_peak_memory() / 2**30,
        loads=info["block_loads"],
        calls=sum(len(e["ane"] if batch else e["ane_windows"]) for e in events),
        maxdiff=int(diff.max()),
        mae=float(np.mean(diff)),
        psnr=float(10 * np.log10(255**2 / mse)) if mse else None,
        sha=hashlib.sha256(frames.tobytes()).hexdigest(),
    )
    print(out, flush=True)
    with dest.open("x") as f:
        json.dump(dict(**out, events=events), f, indent=2)
    if batch:
        np.save(folder / (name + ".npy"), frames)


if __name__ == "__main__":
    with exclusive():
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
