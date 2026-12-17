"""Single controlled run on the archived 5 s sample. Never patches Phosphene on disk."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from h3ane import paths, worker
from h3ane.__main__ import exclusive, parser, request

import heads

root = Path(__file__).resolve().parent
h = Path(sys.argv[1]).resolve()
image = Path(sys.argv[2]).resolve()
label = sys.argv[3]
assert label in ("perhead", "dense", "auto")
target = root / label
history = json.loads((h / "cold/Z.json").read_text())
cache = h / "i2v.npz"
shape = json.loads((h / "shape.json").read_text())
for name, p in [("image", image), ("text_cache", cache)]:
    assert hashlib.sha256(p.read_bytes()).hexdigest() == shape[name]
assert (
    history["settings"]["seed"] == 221436
    and history["packed_rows"] == 13641
    and history["conditioning"]["anchors"] == ["first"]
)
assert (history["prompt_tokens"], history["video_rows"], history["audio_rows"]) == (
    459,
    12768,
    414,
)
with np.load(h / "cold/Z.npz", allow_pickle=False) as z:
    meta = json.loads(str(z["meta"]))
    assert (
        meta["latent_frames"],
        meta["latent_h"],
        meta["latent_w"],
        meta["patch"],
    ) == (37, 28, 48, [1, 2, 2])
base = h.parent / "H3-VAE-20261216/Z-cmd.json"
cmd = json.loads(base.read_text())
assert int(cmd[cmd.index("--seed") + 1]) == 221436
opts = parser().parse_args(
    [
        "render",
        "--seconds",
        "5",
        "--image",
        str(image),
        "--seed",
        "221436",
        "--prompt",
        cmd[10],
        "-o",
        str(target / "result.mp4"),
    ]
)
argv = request(opts)[2] + [
    "--prompt-cache",
    str(target / "prompt.npz"),
    "--dit-resident",
    "first:4",
    "--frames-dir",
    str(target / "frames"),
    "--save-stage-a",
    str(target / "latent.npz"),
]
log = []
steps = []
pending = []
load = worker.load_module
limits = [0.003, 0.005, 0.005]


def swap():
    return int(
        re.search(
            r"Swapouts:\s+(\d+)", subprocess.check_output(["vm_stat"], text=True)
        )[1]
    )


def write(name, obj):
    (target / name).write_text(json.dumps(obj, indent=1))


def collect():
    for n, choice, ratio, remain in pending:
        flags = np.asarray(choice)
        rates = 1 - np.asarray(remain)
        err = np.asarray(ratio)
        assert np.isfinite(err).all() and np.all(rates[flags == 0] == 0)
        log.append(
            dict(
                step=1 + n // 50,
                layer=n % 50,
                counts=np.bincount(flags, minlength=4).tolist(),
                skip=float(rates.mean()),
                heads=flags.tolist(),
                fractions=rates.tolist(),
                probes=err.tolist(),
            )
        )
    pending.clear()
    write("heads.json", log)


def instrument(name, path):
    mod = load(name, path)
    if name != "generate_staged":
        return mod
    from h3ane import flash, runtime
    from minimax_h3_mlx import dit

    net = dit.MiniMaxH3DiT.__call__
    original = runtime.transformer

    def stop(*args, **kwargs):
        raise RuntimeError("Unexpected native fallback; abort the test")

    dit.TransformerBlock.__call__ = stop

    def sparse(q, k, v, scale):
        n = len(log) + len(pending)
        assert (
            n // 50 == len(steps)
            and q.shape == (1, 56, 13641, 128)
            and scale == 128**-0.5
        )
        y, choices, errs, mask = heads.run(q, k, v, limits[len(steps)])
        kept = mx.mean(mask.astype(mx.float32), axis=(1, 2))
        mx.async_eval(y, choices, errs, kept)
        pending.append((n, choices, errs, kept))
        return y

    if label == "perhead":
        flash.dense = sparse

    def layer(w, *args, **kw):
        n = w.count // 2
        assert (
            w.split == 7216
            and w.rows == 13641
            and w.flash_attention == (label != "auto")
        )
        if label == "perhead" and pending and n % 5 == 0:
            collect()
        if n % 5 == 0:
            print(
                "progress",
                n,
                "/150",
                round(time.perf_counter() - start, 2),
                "skip",
                round(float(np.mean([e["skip"] for e in log[-5:]])), 4)
                if log
                else None,
                flush=True,
            )
        return original(w, *args, **kw)

    runtime.transformer = layer

    def timed(self, *args, **kwargs):
        t = time.perf_counter()
        out = net(self, *args, **kwargs)
        mx.eval(out)
        dt = time.perf_counter() - t
        if label == "perhead":
            collect()
        assert all(mx.all(mx.isfinite(x)).item() for x in out)
        raw = [
            hashlib.sha256(
                memoryview(mx.contiguous(x).view(mx.uint8)).cast("B")
            ).hexdigest()
            for x in out
        ]
        steps.append(
            dict(
                seconds=dt,
                video_sha256=raw[0],
                audio_sha256=raw[1],
                swapout=swap() - sw,
            )
        )
        write("steps.json", steps)
        print("STEP", len(steps), dt, flush=True)
        return out

    dit.MiniMaxH3DiT.__call__ = timed
    return mod


worker.load_module = instrument
with exclusive():
    paths.check_host()
    paths.check_idle()
    assert paths.valid_assets()
    target.mkdir(exist_ok=False)
    shutil.copyfile(cache, target / "prompt.npz")
    sw = swap()
    start = time.perf_counter()
    code = worker.main("flash_attention" if label != "auto" else "auto", argv)
    elapsed = time.perf_counter() - start
    assert not code and len(steps) == 3
    d = json.loads((target / "result.metrics.json").read_text())
    assert (
        d["status"] == "done"
        and d["delivered_frames"] == 120
        and d["packed_rows"] == 13641
    )
    a = d["h3ane"]
    assert a["projections"] == 300 and a["vae_calls"] == 1764
    if label != "auto":
        assert a["flash_calls"] == 150
    if label == "perhead":
        assert len(log) == 150
    write(
        "verify.json",
        dict(elapsed=elapsed, limits=limits, swapout=swap() - sw, counts=a),
    )
    print("FINISHED", elapsed, d["total_seconds"], a, flush=True)
