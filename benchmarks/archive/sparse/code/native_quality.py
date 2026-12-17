import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
root = Path.home() / "Library/Caches/h3-history/H3-deploy-20261217/sample1/Z-source"
ref = np.stack([np.array(Image.open(root / f"frame_{i:05d}.png")) for i in range(22)])
assert hashlib.sha256(ref.tobytes()).hexdigest() == json.load(open("A1.json"))["sha"]


def y(s):
    return s[..., 0] * 0.2126 + s[..., 1] * 0.7152 + s[..., 2] * 0.0722


def ssim(x, y):
    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)[5:-5, 5:-5]

    u, v = blur(x), blur(y)
    a, b = u * u, v * v
    c, d = (255 * 0.01) ** 2, (255 * 0.03) ** 2
    return float(
        np.mean(
            ((2 * u * v + c) * (2 * (blur(x * y) - u * v) + d))
            / ((a + b + c) * (blur(x * x) + blur(y * y) - a - b + d))
        )
    )


stock = ref
ref = np.load("GPU.npy")
for name in sys.argv[1:]:
    x = stock if name == "A1" else np.load(name + ".npy")
    assert (
        hashlib.sha256(x.tobytes()).hexdigest()
        == json.load(open(name + ".json"))["sha"]
    )
    ss = [ssim(y(a.astype("d")), y(b.astype("d"))) for a, b in zip(ref, x, strict=True)]
    d = x.astype(np.int16) - ref
    adj = np.abs(np.diff(d, axis=0))
    yy, xx = np.indices((448, 768))
    mask = (
        ((xx >= 160) & (xx < 256))
        | ((xx >= 336) & (xx < 416))
        | ((xx >= 512) & (xx < 592))
        | ((yy >= 192) & (yy < 256))
    )
    info = dict(
        psnr=float(10 * np.log10(255**2 / np.mean(d.astype("d") ** 2))),
        mae=float(np.abs(d).mean()),
        mean_ssim=float(np.mean(ss)),
        min_ssim=min(ss),
        worst=int(np.argmin(ss)),
        per_frame=ss,
        temporal_error=float(adj.mean()),
        reference_change=float(np.abs(np.diff(ref.astype(np.int16), axis=0)).mean()),
        new_change=float(np.abs(np.diff(x.astype(np.int16), axis=0)).mean()),
        seam_mae=float(np.abs(d[:, mask]).mean()),
        rest_mae=float(np.abs(d[:, ~mask]).mean()),
    )
    Path(name + ".native.json").write_text(json.dumps(info, indent=2))
    print(name, {k: round(v, 5) for k, v in info.items() if k != "per_frame"})
