"""One VAE graph, inputs for the original per-layer FP16 weights and biases."""

import json
import shutil
import sys
import time
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan


def build(m):
    if m != 1797:
        raise ValueError("Only 1797 rows supported")
    dest = Path(f"dynamic_{m}.mlmodelc")
    assert not dest.exists()
    start = time.perf_counter()

    def spec(r, c):
        return mb.TensorSpec(shape=(1, 1, r, c), dtype=types.fp16)

    @mb.program(
        input_specs=[
            spec(m, 2048),
            spec(16384, 2048),
            spec(2048, 8192),
            spec(1, 16384),
            spec(1, 2048),
        ],
        opset_version=ct.target.macOS14,
    )
    def program(act, w1, w2, b1, b2):
        p = mb.add(x=mb.matmul(x=act, y=w1, transpose_y=True), y=b1)
        g, v = mb.split(x=p, num_splits=2, axis=3)
        h = mb.mul(x=mb.silu(x=g), y=v)
        return mb.add(x=mb.matmul(x=h, y=w2, transpose_y=True), y=b2, name="proj")

    unit = ct.ComputeUnit.CPU_AND_NE
    ml = ct.convert(
        program,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_units=unit,
        compute_precision=ct.precision.FLOAT16,
    )
    path = ml.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(path, compute_units=unit)
    ops = []
    for op in plan.model_structure.program.functions["main"].block.operations:
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if u:
            ops.append([op.operator_name, type(u.preferred_compute_device).__name__])
    print("PLAN", m, ops, flush=True)
    shutil.copytree(path, dest)
    dest.with_suffix(".json").write_text(
        json.dumps(dict(rows=m, seconds=time.perf_counter() - start, ops=ops))
    )


if __name__ == "__main__":
    for m in sys.argv[1:]:
        build(int(m))
