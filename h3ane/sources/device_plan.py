"""Keep the Core ML structure alive while querying its operation handles."""

import time

from coremltools.models.compute_plan import MLComputePlan


def ane_plan(path, units, count):
    for delay in (0, 0.1, 0.3, 0.5, 1.0):
        time.sleep(delay)
        plan = MLComputePlan.load_from_path(path, compute_units=units)
        structure = plan.model_structure
        operations = structure.program.functions["main"].block.operations
        result = []
        for op in operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage:
                result.append(
                    [op.operator_name, type(usage.preferred_compute_device).__name__]
                )
        if len(result) == count and all(
            dev == "MLNeuralEngineComputeDevice" for _, dev in result
        ):
            return result
    raise RuntimeError(f"Cannot confirm ANE compute plan for {path}: {result}")
