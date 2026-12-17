"""仅在单条 H3 视频窗口内安装。无跨任务全局模型或激活缓存。"""

from contextlib import contextmanager
from unittest.mock import patch

import mlx.core as mx
from minimax_h3_mlx import dit

from .attention import fused, row
from .decode import grouped
from .entry import AccelerationError, choose, message
from .kernels import rank_add
from .native import Worker
from .vae_cache import MIN_AVAILABLE_GIB, model_session


def transformer(worker, b, x, modulation, idx, rotary):
    a = b.attn
    n = worker.rows
    sh, sc, gate, sh2, sc2, gate2 = modulation
    assert a.head_dim == 128 and a.heads == 56 and a.q_norm.eps == a.k_norm.eps == 1e-5
    assert x.shape == (1, n, 5376) and x.dtype == mx.bfloat16
    if worker.count % 100 == 0:
        assert all(mx.array_equal(t[:, :48], t[:, 48:]).item() for t in rotary)
        assert 0 <= idx.min().item() and idx.max().item() < sc.shape[0]
    assert all(t.shape == sc.shape for t in modulation)
    h = row(b.norm1(x), idx, sc, sh)
    z = worker.project(a.qkv_proj, h, worker.split).reshape(1, n, 56, 3, 128)
    q, k, v = fused(z, a.q_norm.weight, a.k_norm.weight, *rotary, headfirst=True)
    mx.async_eval(q, k, v)
    del z, h
    if worker.flash_attention and a.scale == 128**-0.5:
        from .flash import dense

        t = dense(q, k, v, a.scale).reshape(1, n, 7168)
        worker.flash_calls += 1
    else:
        t = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale)
        t = t.transpose(0, 2, 1, 3).reshape(1, n, 7168).astype(x.dtype)
    residual = worker.packed_residual(a.out_proj, t, x, idx, gate)
    x = (
        residual
        if residual is not None
        else row(x, idx, gate, worker.attention_output(a.out_proj, t), True)
    )
    del residual
    h = row(b.norm2(x), idx, sc2, sh2)
    mid = worker.project(b.mlp.fc1, h, worker.split, activate=True)
    m = b.mlp.fc2
    assert m.lora_scales == [1.0] and m.base.bits == 6 and mid.shape == (1, n, 14336)
    residual = worker.packed_residual(m, mid, x, idx, gate2)
    if residual is not None:
        return residual
    y = worker.gpu(m.base, mid)
    u, v = m.lora_a[0], m.lora_b[0]
    low = mid @ u.T
    out = rank_add(y, low, v) if u.shape[0] <= 32 else y + low @ v.T
    return row(x, idx, gate2, out, True)


@contextmanager
def session(mod, record, data, *, variant="auto"):
    worker = None
    disabled = False
    old_block = dit.TransformerBlock.__call__
    old_decode = mod.decode_video
    settings = record.data["settings"]
    plan = settings["memory_plan"]
    free = plan["machine"]["available_gib"]
    planned = plan["admission"]["need_gib"]
    frames = settings["frames"]

    def release():
        nonlocal worker
        if worker is not None:
            data["projections"] = worker.count
            if worker.metal_q6:
                data["metal_q6_calls"] = worker.q6_calls
            if worker.packed_q6:
                data["fused_outputs"] = worker.fused_outputs
            if variant == "flash_attention":
                data["flash_calls"] = worker.flash_calls
            worker.close()
            worker = None

    def block(b, x, modulation, adaln_indices, rotary, mask=None):
        nonlocal worker, disabled
        if disabled:
            return old_block(b, x, modulation, adaln_indices, rotary, mask)
        if worker is None:
            n = x.shape[1]
            m = choose(frames, n)
            reason = None
            if not m or mask is not None or rotary is None or x.shape != (1, n, 5376):
                reason = "shape"
            elif free < planned + 0.5:
                reason = "memory"
            try:
                if not reason:
                    selected = variant in ("metal_q6", "packed_q6") and (
                        frames,
                        n,
                        m,
                    ) == (22, 2541, 1344)
                    worker = Worker(
                        n,
                        m,
                        metal_q6=selected,
                        packed_q6=selected and variant == "packed_q6",
                    )
                    if variant == "flash_attention":
                        worker.flash_attention = (frames, n, m) == (
                            124,
                            13641,
                            7216,
                        ) and b.attn.scale == 128**-0.5
                        data[variant] = (
                            "enabled" if worker.flash_attention else "unsupported_shape"
                        )
                    elif variant not in ("auto", "reuse_vae"):
                        data[variant] = "enabled" if selected else "unsupported_shape"
                    for width in (21504, 28672):
                        worker.load(m, 5376, width)
            except Exception as exc:
                release()
                reason = "init_" + type(exc).__name__
            if reason:
                disabled = True
                data.update(dit="native", dit_reason=reason, rows=n)
                message(data)
                return old_block(b, x, modulation, adaln_indices, rotary, mask)
            data.update(
                dit="ane_gpu", rows=n, ane_rows=m, ane_percent=round(100 * m / n, 2)
            )
            message(data)
            record.flush()
        try:
            assert mask is None and rotary is not None
            return transformer(worker, b, x, modulation, adaln_indices, rotary)
        except Exception as exc:
            raise AccelerationError(str(exc)) from exc

    def decode(model, *args, **kwargs):
        # All predictions have been consumed. Free the denoiser's host and MLX workspaces first.
        release()
        if data.get("dit") == "ane_gpu" and data["projections"] != 300:
            raise AccelerationError("unexpected number of projections")
        if free < planned + 0.25 or not model.use_tiling:
            data.update(vae="native", vae_reason="memory_or_geometry")
            return old_decode(model, *args, **kwargs)
        old_batch = model.decode_batch
        chunks = (frames - 5) // 17
        batch = min(4, chunks)
        try:
            model.decode_batch = 8
            reuse = variant == "reuse_vae" and chunks == 7
            if reuse:
                from minimax_h3_mlx.memory_plan import machine_memory

                reuse = machine_memory()["available_gib"] >= MIN_AVAILABLE_GIB
                data["reuse_vae"] = "enabled" if reuse else "streaming_low_memory"
            with model_session(retain=reuse) as models:
                with grouped(batch, models=models) as events:
                    result = old_decode(model, *args, **kwargs)
                if variant == "reuse_vae":
                    data.update(
                        vae_model_loads=models.loads, vae_model_hits=models.hits
                    )
            calls = sum(len(e["ane_windows"]) for e in events)
            assert calls == 36 * 7 * chunks
            data.update(
                vae="ane_gpu",
                vae_ane_tiles=7,
                vae_calls=calls,
                vae_blocks=len(events),
                temporal_groups=[e["segments"] for e in events if e["layer"] == 0],
            )
            settings["vae_decode_batch"] = 8
            return result
        except mod.LivePreviewAborted:
            raise
        except Exception as exc:
            # 只重解码。原去噪输出仍在函数参数中，不重新抽样。
            if variant == "reuse_vae":
                data["reuse_vae"] = "fallback_native"
            data.update(vae="native", vae_reason="fallback_" + type(exc).__name__)
            message(data)
        finally:
            model.decode_batch = old_batch
        mx.clear_cache()
        return old_decode(model, *args, **kwargs)

    with (
        patch.object(dit.TransformerBlock, "__call__", block),
        patch.object(mod, "decode_video", decode),
    ):
        try:
            yield
        finally:
            release()
