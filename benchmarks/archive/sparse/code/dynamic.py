import ctypes as ct
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from minimax_h3_mlx.vae_stream import _StreamedViTBlock
from mlx.utils import tree_flatten, tree_unflatten

HERE = Path(__file__).resolve().parent
clock = time.perf_counter


class Dynamic:
    def __init__(self, batch):
        if batch != 1:
            raise ValueError("Only the tested single-tile variant is supported")
        self.batch = batch
        self.m = batch * 1797
        self.lib = ct.CDLL(str(HERE / "dynamic.dylib"))
        self.lib.load_ff.argtypes = [ct.c_int, ct.c_char_p]
        self.lib.forward_ff.argtypes = [
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_void_p),
            ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.release_ff.argtypes = [ct.c_int]
        self.lib.release_ff.restype = None
        f = HERE / f"dynamic_{self.m}.mlmodelc"
        plan = json.loads(f.with_suffix(".json").read_text())
        assert len(plan["ops"]) == 7 and all(
            v == "MLNeuralEngineComputeDevice" for k, v in plan["ops"]
        )
        if not self.lib.load_ff(0, os.fsencode(f)):
            raise RuntimeError("load model")

    def predict(self, x, weights):
        assert x.shape == (self.batch, 1797, 2048)
        arrays = [x, *weights]
        assert all(a.flags.c_contiguous and a.dtype == np.float16 for a in arrays)
        out = np.empty_like(x)
        times = np.empty(3, dtype=np.float64)
        ptrs = (ct.c_void_p * 5)(*[a.ctypes.data for a in arrays])
        result = self.lib.forward_ff(
            0, self.m, ptrs, out.ctypes.data, times.ctypes.data
        )
        if result != 1:
            raise RuntimeError(f"prediction failure {result}")
        return out, times.tolist()

    def close(self):
        self.lib.release_ff(0)


@contextmanager
def dynamic(batch, tiles):
    assert tiles % batch == 0 and 0 < tiles <= 8
    events = []
    t = clock()
    api = Dynamic(batch)
    init = clock() - t
    pool = ThreadPoolExecutor(1)

    def layer(self, x, rotary, compute):
        i = self._index
        assert (
            i == len(events) % 36
            and x.shape == (8, 1797, 2048)
            and compute == mx.float16
        )
        mx.eval(x, *rotary)
        net = self._factory()
        w = self._stream.weights(i)
        assert set(w) == {k for k, _ in tree_flatten(net.parameters())}
        net.update(tree_unflatten(list(w.items())))
        params = [
            np.asarray(w["ff." + k])
            for k in ("w1.weight", "w2.weight", "w1.bias", "w2.bias")
        ]
        assert [a.shape for a in params] == [
            (16384, 2048),
            (2048, 8192),
            (16384,),
            (2048,),
        ]
        start = clock()
        futures = []
        slices = []
        for f in range(0, tiles, batch):
            s = slice(f, f + batch)
            r = tuple(val[s] for val in rotary)
            h = x[s]
            a = net.norm1(h).astype(compute)
            out = h + net.attn.mixed(a, r, compute).astype(mx.float32) * net.scale1
            inp = mx.contiguous(net.norm2(out).astype(compute))
            mx.eval(out, inp)
            futures.append((out, pool.submit(api.predict, np.asarray(inp), params)))
        if tiles < 8:
            tail = net(x[tiles:], tuple(v[tiles:] for v in rotary), compute)
            mx.eval(tail)
        gpu = clock() - start
        ane = []
        for out, job in futures:
            y, times = job.result()
            ane.append(times)
            slices.append(out + mx.array(y).astype(mx.float32) * net.scale2)
        if tiles < 8:
            slices.append(tail)
        val = mx.concatenate(slices, axis=0)
        mx.eval(val)
        dt = clock() - start
        events.append(
            dict(
                layer=i,
                ane=ane,
                ane_s=sum(u[1] - u[0] for u in ane),
                gpu_s=gpu,
                seconds=dt,
                init=init if not i else 0,
            )
        )
        if i in (0, 1, 17, 35):
            print("layer", i, dt, gpu, events[-1]["ane_s"], flush=True)
        return val

    try:
        with patch.object(_StreamedViTBlock, "__call__", layer):
            yield events
    finally:
        pool.shutdown(wait=True)
        api.close()
