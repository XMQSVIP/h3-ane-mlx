"""Platform paths. The standalone runner never writes into Phosphene's model tree."""

import json
import os
import platform
import sys
from pathlib import Path

SUPPORT = Path.home() / "Library/Application Support"
HOME = SUPPORT / "Phosphene"
BASE = (
    Path(os.environ.get("H3ANE_HOME", str(SUPPORT / "h3-ane-mlx")))
    .expanduser()
    .absolute()
)
ASSETS = BASE / "assets"
VERSION = "v5.2.14"
APP = HOME / "app" / VERSION
LAUNCHER = APP / "scripts/h3_small/run.py"
ENGINE = APP / "minimax-h3-mlx"
PYTHON = ENGINE / ".venv/bin/python"
RUNNER = ENGINE / "scripts/generate_staged.py"
MODELS = HOME / "models/hailuo-h3"
DIT = MODELS / "models/h3-dit-q6"
COMPACT = MODELS / "models/ddalcu-q8"
VAE = COMPACT / "video_vae.safetensors"
LORA = (
    MODELS
    / "turbo-lora/runner-layout/minimax_h3_taomate_3step_lora_avg_rank_19_bf16.safetensors"
)
TEXT = MODELS / "models/h3-small-pack/text-encoder-q4"
TEXT_CONFIG = MODELS / "models/upstream-meta/FL2VA/text_encoder/config.json"
BIN = HOME / "runtime/bin"


def check_host():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Requires an arm64 Mac and the Phosphene H3 installation.")
    if not __debug__:
        raise RuntimeError("Python -O is unsupported. Runtime checks must be active.")
    info = json.loads((HOME / "install.json").read_text())
    if info.get("channel") != "free" or Path(info["code"]).resolve() != APP:
        raise RuntimeError(
            f"Requires Phosphene Free {VERSION}. Leave other versions unchanged."
        )
    if not any(DIT.glob("*.safetensors")):
        raise FileNotFoundError(f"No Q6 model shards in {DIT}")
    for path in (
        LAUNCHER,
        PYTHON,
        RUNNER,
        VAE,
        LORA,
        DIT / "config.json",
        DIT / "quant_config.json",
        TEXT / "text_encoder.safetensors",
        TEXT_CONFIG,
        BIN / "ffmpeg",
        BIN / "ffprobe",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)


def check_idle():
    queue = HOME / "state/panel_queue.json"
    if queue.exists():
        state = json.loads(queue.read_text())
        if state.get("current") or state.get("queue"):
            raise RuntimeError(
                "Phosphene has pending jobs. Wait for the local queue to finish."
            )


def identity(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def inventory(root=ASSETS):
    models = [
        VAE,
        LORA,
        DIT / "config.json",
        DIT / "quant_config.json",
        *sorted(DIT.glob("*.safetensors")),
    ]
    engine = [
        RUNNER,
        *[
            ENGINE / "minimax_h3_mlx" / name
            for name in ("dit.py", "video_vae.py", "vae_stream.py", "lora.py")
        ],
    ]
    return {
        "models": {str(p.relative_to(HOME)): identity(p) for p in models + engine},
        "assets": {
            str(p.relative_to(root)): identity(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "manifest.json"
        },
    }


def valid_assets(root=ASSETS):
    try:
        files = json.loads((root / "manifest.json").read_text())
        return bool(files.get("assets")) and files == inventory(root)
    except (OSError, ValueError, TypeError, AttributeError):
        return False
