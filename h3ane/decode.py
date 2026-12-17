"""把相邻的完整时间段放在批次维。保留各次原有解码及帧重叠融合，不跨段做注意力。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import mlx.core as mx
import numpy as np
from minimax_h3_mlx.vae_stream import _StreamedViTBlock
from minimax_h3_mlx.video_vae import VideoVAE
from mlx.utils import tree_flatten, tree_unflatten

from .vae_cache import model_session


class WindowQueue:
    """原版切段和融合仍由 VideoVAE 负责。每次返回在批次中独立解码的一段。"""

    def __init__(self, vae, z, count, batch):
        self.vae = vae
        self.z = z
        self.count = count
        self.batch = batch
        self.pos = 0
        self.pending = []

    def __getattr__(self, key):
        return getattr(self.vae, key)

    def _decode_clip(self, clip):
        if not self.pending:
            stride = self.vae.tokens_chunk_size
            length = stride + self.vae.token_overlap
            idx = range(self.pos, min(self.pos + self.batch, self.count))
            parts = [self.z[:, i * stride : i * stride + length] for i in idx]
            assert all(x.shape == clip.shape for x in parts)
            pred = self.vae._decode_clip(mx.concatenate(parts, axis=0))
            assert pred.shape[0] == len(parts)
            mx.eval(pred)
            self.pending = list(mx.split(pred, len(parts), axis=0))
        self.pos += 1
        return self.pending.pop(0)


@contextmanager
def grouped(batch=4, *, models=None):
    if models is None:
        with model_session(retain=False) as stream:
            with grouped(batch, models=stream) as events:
                yield events
        return
    with models.use():
        with _grouped(batch, models) as events:
            yield events


@contextmanager
def _grouped(batch, models):
    original = VideoVAE._decoded_pieces
    saved = _StreamedViTBlock.__call__
    api = models.api
    log = []

    def pieces(self, z, num_chunks):
        assert (
            num_chunks in (1, 4, 7)
            and self.decode_batch == 8
            and self.use_tiling
            and z.shape[0] == 1
        )
        proxy = WindowQueue(self, z, num_chunks, batch)
        yield from original(proxy, z, num_chunks)

    with ThreadPoolExecutor(1) as load, ThreadPoolExecutor(1) as worker:
        next_weight = None

        def layer(self, x, rotary, compute):
            nonlocal next_weight
            i = self._index
            n = x.shape[0] // 8
            assert (
                1 <= n <= batch
                and x.shape == (n * 8, 1797, 2048)
                and i == len(log) % 36
            )
            assert compute == mx.float16 and x.dtype == mx.float32
            if i == 0:
                next_weight = load.submit(models.load, i)
            mx.eval(x, *rotary)
            net = self._factory()
            weights = self._stream.weights(i)
            assert set(weights) == {k for k, _ in tree_flatten(net.parameters())}
            net.update(tree_unflatten(list(weights.items())))
            loading = next_weight.result()
            if i < 35:
                next_weight = load.submit(models.load, i + 1)
            start = api.clock()
            pending = []
            gpu = []
            # 原有 8 个空间块各含 n 个时间段。按段轮转，ANE 处理前 7 块。
            for j in range(n):
                for tile in range(8):
                    s = tile * n + j
                    sl = slice(s, s + 1)
                    h = x[sl]
                    r = tuple(v[sl] for v in rotary)
                    t = api.clock()
                    if tile == 7:
                        out = net(h, r, compute)
                        mx.eval(out)
                        pending.append((s, out, None))
                    else:
                        a = net.norm1(h).astype(compute)
                        out = (
                            h
                            + net.attn.mixed(a, r, compute).astype(mx.float32)
                            * net.scale1
                        )
                        inp = mx.contiguous(
                            net.norm2(out).astype(compute).transpose(0, 2, 1)
                        )
                        mx.eval(out, inp)
                        pending.append(
                            (s, out, worker.submit(api.infer, i, np.asarray(inp)))
                        )
                    gpu.append((t, api.clock()))
            gpu_end = api.clock()
            outputs = [None] * (8 * n)
            windows = []
            for s, out, job in pending:
                if job is not None:
                    y, w = job.result()
                    windows += w
                    out = (
                        out
                        + mx.array(y).transpose(0, 2, 1).astype(mx.float32) * net.scale2
                    )
                outputs[s] = out
            result = mx.concatenate(outputs, axis=0)
            mx.eval(result)
            models.finished(i)
            end = api.clock()
            log.append(
                dict(
                    layer=i,
                    segments=n,
                    gpu_windows=gpu,
                    ane_windows=windows,
                    seconds=end - start,
                    load=loading,
                    ane=sum(b - a for a, b in windows),
                    gpu=sum(b - a for a, b in gpu),
                    after_gpu=end - gpu_end,
                    overlap=sum(
                        max(0, min(b, d) - max(a, c))
                        for a, b in gpu
                        for c, d in windows
                    ),
                )
            )

            return result

        VideoVAE._decoded_pieces = pieces
        _StreamedViTBlock.__call__ = layer
        try:
            yield log
        finally:
            VideoVAE._decoded_pieces = original
            _StreamedViTBlock.__call__ = saved
            load.shutdown(wait=True)
            worker.shutdown(wait=True)
