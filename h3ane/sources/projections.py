import json
import shutil
import sys
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from device_plan import ane_plan


def model(rows, d, n, attempt):
    name = f"mm_{rows}_{d}_{n}_row"
    if Path(name + ".json").is_file():
        return

    def spec(*args):
        return mb.TensorSpec(shape=args, dtype=types.fp16)

    specs = [spec(1, 1, rows, d), spec(1, 1, n, d)]
    # Distinct names avoid ambiguity when Core ML caches different matrix shapes.
    output = f"proj_{rows}_{n}_{attempt}"

    @mb.program(input_specs=specs, opset_version=ct.target.macOS14)
    def prog(act, wt):
        return mb.matmul(x=act, y=wt, transpose_y=True, name=output)

    unit = ct.ComputeUnit.CPU_AND_NE
    ml = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_units=unit,
        compute_precision=ct.precision.FLOAT16,
    )
    compiled = ml.get_compiled_model_path()
    try:
        ops = ane_plan(compiled, unit, 1)
    except RuntimeError as exc:
        print(exc, flush=True)
        return False
    print("PLAN", name, ops, flush=True)
    path = Path(name + ".mlmodelc")
    if not path.exists():
        shutil.copytree(compiled, path)
    Path(name + ".json").write_text(json.dumps(ops))


if __name__ == "__main__":
    retry = False
    for rows in (1344, 4096, 4480, 4800, 6864, 7216, 7616):
        for width in (21504, 28672):
            if model(rows, 5376, width, int(sys.argv[1])) is False:
                retry = True
    if retry:
        sys.exit(75)
