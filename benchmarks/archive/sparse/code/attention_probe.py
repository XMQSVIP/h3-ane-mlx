"""Paired offline analysis of pruning 16-key blocks shared by 64 queries."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from h3ane import paths
from h3ane.__main__ import exclusive

capture = Path(sys.argv[1])
sample = Path(sys.argv[2])
with np.load(sample / "cold/Z.npz", allow_pickle=False) as z:
    meta = json.loads(str(z["meta"]))
cfg = json.loads((sample / "cold/Z.json").read_text())
assert (meta["latent_frames"], meta["latent_h"], meta["latent_w"], meta["patch"]) == (
    37,
    28,
    48,
    [1, 2, 2],
)
assert cfg["packed_rows"] == 13641 and cfg["conditioning"]["anchors"] == ["first"]
K = 16
N = 37 * 14 * 24
R = 13641 - N
Q = 64
M = 16
COL = N // K
assert COL * K == N
pos = np.rint(np.linspace(0, N - Q, M)).astype("i")
idx = mx.array((R + pos[:, None] + np.arange(Q)[None, :]).reshape(-1).astype("i"))


def main():
    paths.check_host()
    paths.check_idle()
    mx.set_memory_limit(5 << 30)
    mx.set_cache_limit(256 << 20)
    results = []
    for layer in [0, 1, 3]:
        block = mx.load(str(capture / f"layer{layer}.safetensors"))
        heads = block["q"].shape[1]
        assert block["q"].shape == (1, heads, 13641, 128)
        for start in range(0, heads, 2):
            q, k, v = (
                block[key][0, start : start + 2].astype(mx.float32)
                for key in ["q", "k", "v"]
            )
            q = mx.take(q, idx, axis=1)
            scores = (q @ k.swapaxes(-1, -2)) * (128**-0.5)
            p = mx.softmax(scores, axis=-1, precise=True)
            ref = p @ v
            prob = mx.mean(
                mx.sum(p[:, :, R:].reshape(2, M, Q, COL, K), axis=-1), axis=2
            )
            cheap = mx.mean(q.reshape(2, M, Q, 128), axis=2) @ mx.mean(
                k[:, R:].reshape(2, COL, K, 128), axis=2
            ).swapaxes(-1, -2)
            den = mx.sum(ref * ref, axis=(1, 2))
            mx.eval(p, ref, den, prob, cheap)
            for variant, rank in [("full_scores", prob), ("mean_qk", cheap)]:
                order = mx.argsort(mx.argsort(-rank, axis=-1), axis=-1)
                for keep in (583, 389):
                    use = (order < keep)[:, :, None, :, None]
                    x = mx.where(use, p[:, :, R:].reshape(2, M, Q, COL, K), 0).reshape(
                        2, M * Q, N
                    )
                    x = mx.concatenate([p[:, :, :R], x], axis=-1)
                    mass = mx.sum(x, axis=-1, keepdims=True)
                    out = (x / mass) @ v
                    err = mx.sum((ref - out) ** 2, axis=(1, 2))
                    values = mx.stack(
                        [
                            mx.mean(mass, axis=(1, 2)),
                            mx.min(mass, axis=(1, 2)),
                            den,
                            err,
                        ],
                        axis=1,
                    )
                    values = np.asarray(values)
                    assert np.isfinite(values).all()
                    for j, (avg, lo, total, diff) in enumerate(values.tolist()):
                        results.append(
                            dict(
                                layer=layer,
                                head=start + j,
                                variant=variant,
                                keep=keep,
                                mass=avg,
                                minimum=lo,
                                energy=total,
                                error=diff,
                                rel=(diff / total) ** 0.5,
                            )
                        )
                    del x, out
            del p, ref, scores, q, k, v
        print("layer", layer, "heads", heads, flush=True)
        Path("attention.json").write_text(json.dumps(results, indent=1))
    for layer in (0, 1, 3):
        for variant in ("full_scores", "mean_qk"):
            for keep in (583, 389):
                rows = [
                    r
                    for r in results
                    if r["layer"] == layer
                    and r["variant"] == variant
                    and r["keep"] == keep
                ]
                print(
                    layer,
                    variant,
                    keep,
                    "mass",
                    round(np.mean([r["mass"] for r in rows]), 6),
                    "relative error",
                    round(
                        (sum(r["error"] for r in rows) / sum(r["energy"] for r in rows))
                        ** 0.5,
                        6,
                    ),
                    "heads <1%",
                    sum(r["rel"] < 0.01 for r in rows),
                    len(rows),
                    flush=True,
                )


if __name__ == "__main__":
    with exclusive():
        main()
