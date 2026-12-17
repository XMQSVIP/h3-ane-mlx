"""用 VAE 原文件逐层导出前馈网络。每层等价为两个 1x1 卷积，保留 FP16 权重。"""

import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from device_plan import ane_plan

src = (
    Path.home()
    / "Library/Application Support/Phosphene/models/hailuo-h3/models/ddalcu-q8/video_vae.safetensors"
)
with src.open("rb") as f:
    n = int.from_bytes(f.read(8), "little")
    meta = json.loads(f.read(n))


def load(i, key):
    m = meta["decoder.transformer_blocks.%s.ff.%s" % (i, key)]
    assert m["dtype"] == "F16"
    return np.memmap(
        src,
        mode="r",
        dtype="<f2",
        offset=8 + n + m["data_offsets"][0],
        shape=tuple(m["shape"]),
    )


def export(i):
    t = time.perf_counter()
    w1, b1, w2, b2 = weights = [
        load(i, key) for key in ("w1.weight", "w1.bias", "w2.weight", "w2.bias")
    ]
    assert w1.shape == (16384, 2048) and w2.shape == (2048, 8192)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 2048, 1, 1797), dtype=types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(act):
        y = mb.conv(x=act, weight=w1[:, :, None, None], bias=b1, name="up")
        g, v = mb.split(x=y, num_splits=2, axis=1)
        a = mb.mul(x=mb.silu(x=g), y=v)
        return mb.conv(x=a, weight=w2[:, :, None, None], bias=b2, name="proj")

    unit = ct.ComputeUnit.CPU_AND_NE
    ml = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_units=unit,
        compute_precision=ct.precision.FLOAT16,
    )
    compiled = ml.get_compiled_model_path()
    ops = ane_plan(compiled, unit, 5)
    print(i, ops, flush=True)
    assert sum("conv" in op and "NeuralEngine" in dev for op, dev in ops) == 2
    path = Path("compiled") / f"ff{i}.mlmodelc"
    shutil.copytree(compiled, path)
    record = dict(
        index=i,
        seconds=time.perf_counter() - t,
        plan=ops,
        weight_sha256=[hashlib.sha256(x).hexdigest() for x in weights],
    )
    path.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("DONE", i, record["seconds"], flush=True)


Path("compiled").mkdir(exist_ok=True)
for layer in range(36):
    if (Path("compiled") / f"ff{layer}.json").exists() and (
        Path("compiled") / f"ff{layer}.mlmodelc"
    ).is_dir():
        continue
    export(layer)
    gc.collect()
