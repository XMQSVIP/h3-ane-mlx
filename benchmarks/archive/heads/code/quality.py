"""Compare all uncompressed frames, sound, latents, and receipts of the same archived five-second H3 shot."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
BIN = Path.home() / "Library/Application Support/Phosphene/runtime/bin"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def meta(mp4):
    z = json.loads(
        subprocess.check_output(
            [
                str(BIN / "ffprobe"),
                "-v",
                "error",
                "-count_frames",
                "-of",
                "json",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,sample_rate",
                str(mp4),
            ]
        )
    )
    video = next(v for v in z["streams"] if v["codec_type"] == "video")
    sound = next(v for v in z["streams"] if v["codec_type"] == "audio")
    assert (
        int(video["nb_read_frames"]),
        video["width"],
        video["height"],
        video["avg_frame_rate"],
    ) == (120, 768, 448, "24/1")
    assert (
        abs(float(video["duration"]) - 5) < 0.001
        and abs(float(sound["duration"]) - 5) < 0.002
    )
    subprocess.run(
        [
            str(BIN / "ffmpeg"),
            "-v",
            "error",
            "-xerror",
            "-i",
            str(mp4),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return z["streams"]


def luma(x):
    return 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]


def ssim(a, b):
    def mu(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    m, n = mu(a), mu(b)
    u, v = m * m, n * n
    c, d = (255 * 0.01) ** 2, (255 * 0.03) ** 2
    return float(
        np.mean(
            ((2 * m * n + c) * (2 * (mu(a * b) - m * n) + d))
            / ((u + v + c) * (mu(a * a) + mu(b * b) - u - v + d))
        )
    )


def frame(folder, i):
    with Image.open(folder / f"frame_{i:05d}.png") as im:
        assert im.mode == "RGB" and im.size == (768, 448)
        return np.asarray(im, dtype=np.float64)


def edge(y):
    dx = cv2.Sobel(y, cv2.CV_64F, 1, 0, ksize=3)
    dy = cv2.Sobel(y, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(dx, dy)))


def audio(p):
    y = np.frombuffer(
        subprocess.check_output(
            [
                str(BIN / "ffmpeg"),
                "-v",
                "error",
                "-i",
                str(p),
                "-ac",
                "1",
                "-ar",
                "32000",
                "-f",
                "f32le",
                "-",
            ]
        ),
        "<f4",
    )
    assert np.isfinite(y).all()
    return y.astype(np.float64)


def rms(y):
    return float(np.sqrt(np.mean(y**2)))


def main(h, target, out):
    out.mkdir(exist_ok=True)
    a = h / "cold"
    ar = read(a / "Z.json")
    br = read(target / "result.metrics.json")
    for f in [
        "prompt",
        "text_embed_sha256",
        "packed_rows",
        "video_rows",
        "audio_rows",
        "schedule",
        "conditioning",
        "delivered_frames",
    ]:
        assert ar[f] == br[f], f
    for f in [
        "seed",
        "frames",
        "media_mode",
        "height",
        "width",
        "playback_fps",
        "forwards",
        "dit",
        "vae_decode_dtype",
        "first_frame",
        "dit_resident",
    ]:
        assert ar["settings"][f] == br["settings"][f], f
    assert ar["status"] == br["status"] == "done"
    assert sha(a / "Z.mp4") == sha(h / "warm/Z.mp4")
    report = dict(
        streams=meta(target / "result.mp4"),
        hashes=[sha(a / "Z.mp4"), sha(target / "result.mp4")],
    )
    with (
        np.load(a / "Z.npz", allow_pickle=False) as old,
        np.load(target / "latent.npz", allow_pickle=False) as new,
    ):
        for kind in ("audio_rows", "video_rows"):
            u = old[kind].astype(np.float64)
            v = new[kind].astype(np.float64)
            assert u.shape == v.shape and np.isfinite(v).all()
            report[kind] = dict(relative_l2=rms(u - v) / rms(u), rms=[rms(u), rms(v)])
        assert np.array_equal(old["embeds"], new["embeds"])
    y = audio(a / "Z.wav")
    z = audio(target / "result.wav")
    assert len(y) == len(z) == 160000
    report["audio"] = dict(
        seconds=len(z) / 32000,
        rms=[rms(y), rms(z)],
        peak=[float(abs(y).max()), float(abs(z).max())],
        clipped=[int(np.sum(abs(x) >= 1)) for x in (y, z)],
    )
    directories = [a / "Z-source", target / "frames"]
    for fol in directories:
        assert len(list(fol.glob("frame_*.png"))) == 120
    table = []
    prior = None
    for i in range(120):
        x, y = [frame(directory, i) for directory in directories]
        d = x - y
        ref, now = luma(x), luma(y)
        entry = dict(
            frame=i,
            ssim=ssim(ref, now),
            mae=float(np.abs(d).mean()),
            mse=float(np.mean(d * d)),
            edge_ref=edge(ref),
            edge_new=edge(now),
            luma_ref=float(ref.mean()),
            luma_new=float(now.mean()),
        )
        if prior is not None:
            d0, d1 = ref - prior[0], now - prior[1]
            entry.update(
                move_ref=float(abs(d0).mean()),
                move_new=float(abs(d1).mean()),
                temporal_difference=float(abs(d0 - d1).mean()),
            )
        prior = ref, now
        table.append(entry)
    with (out / "frames.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[-1]))
        w.writeheader()
        w.writerows(table)

    def values(k):
        return np.array([r[k] for r in table if k in r])

    summary = {k: float(values(k).mean()) for k in table[-1] if k != "frame"}
    summary.update(
        psnr_db=float(10 * np.log10(255**2 / summary["mse"]))
        if summary["mse"]
        else None,
        min_ssim=float(values("ssim").min()),
        worst=int(values("ssim").argmin()),
        max_move_frame=int(values("move_new").argmax()) + 1,
    )
    for side in ("ref", "new"):
        mv = values("move_" + side)
        summary["repeats_" + side] = int((mv == 0).sum())
        summary["p95_" + side] = float(np.percentile(mv, 95))
        summary["max_move_" + side] = float(mv.max())
    report["frames"] = summary
    (out / "quality.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
