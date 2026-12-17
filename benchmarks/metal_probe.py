"""Benchmark a direct MTLCommandQueue against the installed MLX Q6 path.

Use the engine Python and run from the repo root. Nothing here installs a hook
or touches Phosphene's code. The freshly built library lives only in a temp dir.
"""

import argparse
import ctypes as ct
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from h3ane import paths
from h3ane.__main__ import exclusive
from h3ane.worker import load_module

TILES = ((32, 32), (64, 32), (32, 64), (64, 64), (128, 32))
KERNEL = """
kernel void q6_@M@_@N@(
    device const uint* w [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const bfloat* x [[buffer(3)]],
    device bfloat* result [[buffer(4)]],
    constant int* params [[buffer(5)]],
    uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat ax[@M@*40];
    threadgroup bfloat bw[@N@*40];
    tile.x += params[3];
    qmm_t_impl<bfloat,64,6,true,bfloat,@M@,32,@N@>(
        w,scales,biases,x,result,ax,bw,params[0],params[1],params[2],params[0],
        tile,tid,sg,lane);
}
"""


def shader():
    from h3ane.steel import steel_header

    src = steel_header(standalone=True)
    return src + "".join(
        KERNEL.replace("@M@", str(m)).replace("@N@", str(n)) for m, n in TILES
    )


def compile_probe(folder):
    lib = folder / "queue.dylib"
    subprocess.run(
        [
            "xcrun",
            "clang",
            "-O3",
            "-fobjc-arc",
            "-dynamiclib",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            Path(__file__).with_name("queue.m"),
            "-o",
            lib,
        ],
        check=True,
    )
    api = ct.CDLL(str(lib))
    api.compile_kernels.argtypes = [ct.c_char_p]
    api.allocate.argtypes = [ct.c_int, ct.c_size_t]
    api.allocate.restype = ct.c_void_p
    api.run_q6.argtypes = [ct.c_int] * 6 + [ct.POINTER(ct.c_double)]
    if not api.compile_kernels(shader().encode()):
        raise RuntimeError("Metal shader compilation failed")
    return api


def check():
    paths.check_host()
    paths.check_idle()
    if mx.__version__ != "0.32.5" or mx.device_info()["device_name"] != "Apple M4":
        raise RuntimeError("Tested with Apple M4, MLX 0.32.5 only")
    mx.set_memory_limit(10 << 30)
    mx.set_wired_limit(6 << 30)
    mx.set_cache_limit(512 << 20)


def model():
    compact = load_module("probe_compact", paths.LAUNCHER)
    options, _ = compact.parse(
        [
            "--engine",
            str(paths.ENGINE),
            "--encoder-dir",
            str(paths.TEXT),
            "--",
            str(paths.RUNNER),
        ]
    )
    compact.install(options)
    from minimax_h3_mlx import load, lora
    from minimax_h3_mlx.dit_stream import StreamPolicy

    net = load.load_dit(
        paths.DIT,
        verbose=False,
        stream=StreamPolicy.parse("none", pipeline=False, prefetch=0),
    )
    lora.apply_loras(
        net, [lora.parse_spec(str(paths.LORA) + ":1.0")], mode="runtime", verbose=False
    )
    net.streamer.stream_adapters()
    net.streamer.acquire(0)
    return net


def features(file):
    if file:
        x = mx.load(str(file))["s0_l0"]
    else:
        mx.random.seed(42)
        x = mx.random.normal((1, 2541, 5376)).astype(mx.bfloat16)
    assert x.shape == (1, 2541, 5376) and x.dtype == mx.bfloat16
    mx.eval(x)
    return x


def matrix(api, layer, z, name, rounds):
    b = layer.base
    assert (b.bits, b.group_size, b.mode) == (6, 64, "affine")
    m, k = z.shape[1:]
    n = b.weight.shape[0]
    assert z.dtype == mx.bfloat16 and b.weight.shape == (n, k * 3 // 16)
    assert b.scales.shape == b.biases.shape == (n, k // 64)
    assert b.scales.dtype == b.biases.dtype == mx.bfloat16
    assert b.weight.dtype == mx.uint32 and k % 64 == 0 and n % 128 == 0
    z = mx.contiguous(z)
    mx.eval(z)
    reference = b(z)
    mx.eval(reference)
    ref = np.asarray(reference.view(mx.uint16)).reshape(m, n)
    for i, val in enumerate((b.weight, b.scales, b.biases, z)):
        data = np.ascontiguousarray(np.asarray(val.view(mx.uint16)))
        ptr = api.allocate(i, data.nbytes)
        if not ptr:
            raise MemoryError("Metal input buffer")
        ct.memmove(ptr, data.ctypes.data, data.nbytes)
    ptr = api.allocate(4, 2 * m * n)
    if not ptr:
        raise MemoryError("Metal output buffer")
    result = np.ctypeslib.as_array((ct.c_uint16 * (m * n)).from_address(ptr)).reshape(
        m, n
    )

    def run(key):
        timing = (ct.c_double * 2)()
        mx.synchronize()
        start = time.perf_counter()
        if key == "mlx":
            y = b(z)
            mx.eval(y)
            mx.synchronize()
        else:
            bm, bn, mode = map(int, key.split("/"))
            if not api.run_q6(bm, bn, m, k, n, mode, timing):
                raise RuntimeError(key)
        return [
            (time.perf_counter() - start) * 1e3,
            None if key == "mlx" else (timing[1] - timing[0]) * 1e3,
        ]

    keys = ["mlx", *(f"{bm}/{bn}/0" for bm, bn in TILES), "64/32/1", "64/32/2"]
    times = {key: [] for key in keys}
    for key in keys:
        run(key)
        if key != "mlx":
            changed = int(np.count_nonzero(ref != result))
            if changed:
                raise RuntimeError(f"{key}: {changed} elements differ from MLX")
    for i in range(rounds):
        shift = (i // 2) % len(keys)
        order = keys[shift:] + keys[:shift]
        for key in order if i % 2 == 0 else reversed(order):
            times[key].append(run(key))
    medians = {
        key: round(statistics.median(row[0] for row in runs), 3)
        for key, runs in times.items()
    }
    print(name, m, k, n, medians, flush=True)
    return dict(shape=[m, k, n], wall_median_ms=medians, wall_gpu_ms=times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--output", type=Path, required=True)
    opts = ap.parse_args()
    if opts.rounds < 2:
        ap.error("at least two rounds")
    with (
        exclusive(),
        tempfile.TemporaryDirectory() as folder,
        opts.output.open("x") as f,
    ):
        check()
        api = compile_probe(Path(folder))
        net = model()
        try:
            block = net.blocks[0]
            x = features(opts.input)
            reports = {}
            for name, layer in (
                ("qkv", block.attn.qkv_proj),
                ("fc1", block.mlp.fc1),
                ("fc2", block.mlp.fc2),
            ):
                z = x[:, 1344:, :]
                if name == "fc2":
                    from mlx import nn

                    full = block.mlp.fc1(x)
                    z = nn.silu(full[..., :14336]) * full[..., 14336:]
                reports[name] = matrix(api, layer, z, name, opts.rounds)
            json.dump(reports, f, indent=2)
        finally:
            mx.synchronize()
            net.streamer.release(0)
            net.streamer.close()
            mx.clear_streams()


if __name__ == "__main__":
    main()
