import ctypes as c
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from .kernels import join
from .paths import ASSETS


class Stager:
    def __init__(self):
        self.lib = c.CDLL(str((ASSETS / "stage.dylib").resolve()))
        self.lib.stage.argtypes = [c.c_void_p] * 4 + [c.c_size_t, c.c_int]
        self.lib.stage.restype = None
        self.buffer = np.empty((28672, 5376), dtype=np.float16)

    def arrays(self, b):
        assert (b.group_size, b.bits, b.mode) == (64, 6, "affine")
        assert (
            b.weight.dtype == mx.uint32
            and b.scales.dtype == b.biases.dtype == mx.bfloat16
        )
        sc = b.scales.view(mx.uint16)
        bias = b.biases.view(mx.uint16)
        mats = list(map(np.asarray, [b.weight, sc, bias]))
        n = mats[0].shape[0]
        assert n in (21504, 28672) and mats[0].shape == (n, 1008)
        assert mats[1].shape == mats[2].shape == (n, 84)
        assert all(v.flags.c_contiguous for v in mats)
        return mats

    def cpu(self, mats, parts):
        q, scale, bias = mats
        out = self.buffer[: q.shape[0]]
        t = time.perf_counter()
        self.lib.stage(
            q.ctypes.data,
            scale.ctypes.data,
            bias.ctypes.data,
            out.ctypes.data,
            scale.size,
            parts,
        )
        return out, time.perf_counter() - t


class Split:
    def __init__(self):
        self.api = c.CDLL(str((ASSETS / "bridge.dylib").resolve()))
        self.api.clock_now.restype = c.c_double
        self.api.predict.argtypes = [
            c.c_int,
            c.c_int,
            c.c_void_p,
            c.c_void_p,
            c.c_void_p,
        ]
        self.api.prepare.argtypes = [c.c_int, c.c_char_p]
        self.api.unload.argtypes = [c.c_int]
        self.api.unload.restype = None
        self.clock = self.api.clock_now

    def load(self, i):
        start = self.clock()
        if not self.api.prepare(
            i, os.fsencode((ASSETS / f"compiled/ff{i}.mlmodelc").resolve())
        ):
            raise RuntimeError("Core ML could not load a block")
        return self.clock() - start

    def infer(self, i, act):
        assert (
            act.dtype == np.float16
            and act.flags.c_contiguous
            and act.shape[1:] == (2048, 1797)
        )
        out = np.empty_like(act)
        windows = np.zeros((len(act), 2), dtype=np.float64)
        if not self.api.predict(
            i, len(act), act.ctypes.data, out.ctypes.data, windows.ctypes.data
        ):
            raise RuntimeError("Core ML prediction failed")
        return out, windows.tolist()


class Worker:
    mode = "join"

    def __init__(self, rows, split, *, metal_q6=False, packed_q6=False):
        self.packed_q6 = packed_q6
        self.fuse_adapter = packed_q6
        self.fused_outputs = 0
        self.flash_attention = False
        self.flash_calls = 0
        assert not packed_q6 or (metal_q6 and (rows, split) == (2541, 1344))
        self.metal_q6 = metal_q6
        self.defer_join = metal_q6
        self.q6_calls = 0
        self.rows, self.split = rows, split
        self.slots = {}
        self.stager = Stager()
        self.prefetch = ThreadPoolExecutor(1)
        self.lib = c.CDLL(str((ASSETS / "compute.dylib").resolve()))
        self.lib.matmul.argtypes = [c.c_int] * 4 + [c.c_void_p] * 4
        self.lib.clock_now.restype = c.c_double
        self.lib.prepare.argtypes = [c.c_int, c.c_char_p]
        self.lib.unload.restype = None
        self.now = self.lib.clock_now
        self.models = {}
        self.pool = ThreadPoolExecutor(1)
        self.count = 0

    def load(self, m, d, n):
        key = (m, d, n)
        if key in self.models:
            return self.models[key]
        name = ASSETS / f"mm_{m}_{d}_{n}_row"
        plan = json.loads(name.with_suffix(".json").read_text())
        assert plan == [["ios17.matmul", "MLNeuralEngineComputeDevice"]], plan
        i = len(self.models)
        if not self.lib.prepare(
            i, os.fsencode(name.with_suffix(".mlmodelc").resolve())
        ):
            raise RuntimeError(f"Cannot load {name}")
        self.models[key] = i
        return i

    def close(self):
        self.prefetch.shutdown(wait=True)
        self.pool.shutdown(wait=True)
        for i in self.models.values():
            self.lib.unload(i)

    def project(self, layer, x, m, scale=1.0, activate=False):
        n = layer.base.weight.shape[0]
        if n not in self.slots:
            a = mx.zeros((m, n), dtype=mx.float16)
            mx.eval(a)
            host = np.asarray(a)
            assert (
                not host.flags.owndata
                and host.flags.c_contiguous
                and host.flags.writeable
            )
            assert mx.get_array_buffer_size(a) >= host.nbytes
            self.slots[n] = (a, host)
        return self._project(layer, x, m, scale, activate)

    def run(self, slot, x, w):
        m, d = x.shape
        n = w.shape[0]
        a, dest = self.slots[n]
        assert (
            x.dtype == w.dtype == np.float16
            and x.flags.c_contiguous
            and w.flags.c_contiguous
        )
        assert (
            (m, n) == dest.shape and self.models[m, d, n] == slot and w.shape == (n, d)
        )
        times = np.empty(3, np.float64)
        if not self.lib.matmul(
            slot,
            m,
            d,
            n,
            x.ctypes.data,
            w.ctypes.data,
            dest.ctypes.data,
            times.ctypes.data,
        ):
            raise RuntimeError("ANE matmul")
        return a, times

    def gpu(self, base, x):
        if not self.metal_q6:
            return base(x)
        if self.packed_q6:
            from .packed import project

            y = project(base, x)
        else:
            from .steel import project

            y = project(base, x, bn=64 if x.shape[-1] == 14336 else 32)
        self.q6_calls += 1
        return y

    def packed_residual(self, layer, x, skip, idx, gate):
        """For larger ranks, keep the original reduction order."""
        if not self.fuse_adapter or getattr(layer, "lora_scales", None) != [1.0]:
            return None
        a, b = layer.lora_a[0], layer.lora_b[0]
        if not 1 <= a.shape[0] <= 32 or a.dtype != x.dtype or b.dtype != x.dtype:
            return None
        from .packed import project

        out = project(layer.base, x, residual=(x @ a.T, b, skip, idx, gate))
        self.q6_calls += 1
        self.fused_outputs += 1
        return out

    def attention_output(self, layer, x):
        if not self.metal_q6 or getattr(layer, "lora_scales", None) != [1.0]:
            return layer(x)
        a, b = layer.lora_a[0], layer.lora_b[0]
        if a.dtype != x.dtype or b.dtype != x.dtype or layer.base.bits != 6:
            return layer(x)
        return self.gpu(layer.base, x) + (x @ a.T) @ b.T

    def _project(self, layer, x, m, scale=1.0, activate=False):
        assert (
            self.mode == "join" and m == self.split and x.shape == (1, self.rows, 5376)
        )
        assert scale == 1.0 and layer.lora_scales == [1.0] and x.dtype == mx.bfloat16
        n = layer.base.weight.shape[0]
        assert (n == 28672) == activate
        slot = self.load(m, 5376, n)
        a, b = layer.lora_a[0], layer.lora_b[0]
        weights = self.stager.arrays(layer.base)
        # 此时 GPU 仍可能在完成上一个投影之后的注意力或前馈运算。
        pending = self.prefetch.submit(self.stager.cpu, weights, 24)
        xa = mx.contiguous(x[0, :m, :].astype(mx.float16))
        mx.async_eval(xa)
        tail = self.gpu(layer.base, x[:, m:, :])
        u = x @ a.T
        mx.async_eval(tail, u)
        mx.eval(xa)
        wh, _ = pending.result()
        if self.defer_join:
            # GPU work is already submitted. Let the downstream Metal join
            # depend on it, instead of blocking the host again on tail and u.
            # The next mx.eval(xa) depends on the previous join, so the
            # corresponding host slot is never overwritten while still live.
            head, _ = self.run(slot, np.asarray(xa), wh)
        else:
            job = self.pool.submit(self.run, slot, np.asarray(xa), wh)
            mx.eval(tail, u)
            head, _ = job.result()
        out = join(head, tail, u, b, activate)
        self.count += 1
        return out
