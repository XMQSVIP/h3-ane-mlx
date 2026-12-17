"""Per-process adapter for a single H3 window."""

import json
from functools import wraps
from pathlib import Path

from .paths import LORA, MODELS, RUNNER, VAE, valid_assets

BUCKETS = {22: (1344,), 73: (4096, 4480, 4800), 124: (6864, 7216, 7616)}


class AccelerationError(Exception):
    pass


def choose(frames, rows):
    choices = BUCKETS.get(frames, ())
    if not choices or rows <= 0:
        return 0
    m = min(choices, key=lambda n: abs(n - rows * 1344 / 2541))
    return m if 0.49 <= m / rows <= 0.56 else 0


def eligible(settings, args):
    s = settings
    if (s["width"], s["height"], s["playback_fps"]) != (768, 448, 24) or s[
        "frames"
    ] not in BUCKETS:
        return "geometry"
    if (
        s["media_mode"]
        not in ("text", "first_frame", "audio_drive", "keyframes", "extend")
        or s["chain_windows"] != 1
    ):
        return "mode"
    if (
        s["forwards"] != 3
        or s["draft_decode"] != "full"
        or s["vae_decode_dtype"] != "float16-mixed"
        or s["skip_blocks"]
        or s.get("step_cache_threshold")
        or s.get("revoice_steps")
        or s.get("draft_fps")
        or s.get("references")
        or s.get("draft_cache_dir")
    ):
        return "recipe"
    if not (s["stream_dit"] and s["stream_vae_decoder"] and s["dit_pipeline"]):
        return "memory_plan"
    if (
        Path(s["dit"]).resolve() != MODELS / "models/h3-dit-q6"
        or Path(s["compact_root"]).resolve() != VAE.parent
    ):
        return "model"
    adapters = args.lora or []
    if isinstance(adapters, (str, Path)):
        adapters = [adapters]
    if (
        len(adapters) != 1
        or str(adapters[0]) not in (str(LORA), str(LORA) + ":1", str(LORA) + ":1.0")
        or args.sigma_subset != "50:0,16,33,49"
        or getattr(args, "lora_mode", "runtime") != "runtime"
        or getattr(args, "lora_qkv_permute", False)
        or getattr(args, "lora_fc1_swap", False)
        or getattr(args, "sampler", "euler") != "euler"
    ):
        return "adapter"
    return None


def guard():
    import mlx.core as mx

    if (
        not __debug__
        or mx.__version__ != "0.32.5"
        or mx.device_info()["device_name"] != "Apple M4"
    ):
        return "platform"
    if not valid_assets():
        return "missing_or_changed_assets"
    return None


def message(data):
    print("[h3ane] " + json.dumps(data, ensure_ascii=False, sort_keys=True), flush=True)


def bind(mod, native_reason=None, *, metal_q6=False):
    """Attach only to the runner imported in this worker."""
    if Path(mod.__file__).resolve() != RUNNER:
        raise RuntimeError("Unexpected H3 runner")
    raw = mod.render_window

    @wraps(raw)
    def window(args, record, **kw):
        data = record.data["h3ane"] = {"version": 1, "status": "native"}
        s = record.data["settings"]
        try:
            reason = native_reason or eligible(s, args) or guard()
            if not reason:
                from .runtime import session
        except Exception as exc:
            reason = "preflight_" + type(exc).__name__
        if reason:
            data["reason"] = reason
            message(data)
            record.flush()
            return raw(args, record, **kw)
        data.update(status="starting", frames=s["frames"])
        message(data)
        with session(mod, record, data, metal_q6=metal_q6):
            result = raw(args, record, **kw)
        data["status"] = (
            "accelerated"
            if data.get("projections") or data.get("vae_calls")
            else "native"
        )
        message(data)
        record.flush()
        return result

    mod.render_window = window
