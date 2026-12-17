"""Time the final dense attention kernel on full-shape inputs, without rendering."""

import argparse
import statistics
import time
from pathlib import Path

import mlx.core as mx

from h3ane import paths
from h3ane.__main__ import exclusive
from h3ane.flash import dense


def compare(data, rounds):
    query, key, value = (data[name] for name in ("q", "k", "v"))
    mx.eval(query, key, value)
    scale = 128**-0.5

    def run(use_metal):
        if use_metal:
            return dense(query, key, value, scale)
        out = mx.fast.scaled_dot_product_attention(query, key, value, scale=scale)
        return mx.contiguous(out.transpose(0, 2, 1, 3))

    # Verify all rows, including the partial query and key tiles.
    reference = run(False)
    actual = run(True)
    if not mx.all(mx.isfinite(actual)).item():
        raise ValueError("Non-finite attention output")
    different = mx.sum(actual.view(mx.uint16) != reference.view(mx.uint16)).item()
    print("Different BF16 elements", different, "of", reference.size, flush=True)
    if different:
        raise ValueError("Mismatch against the installed MLX kernel")
    del reference, actual
    times = {"mlx": [], "flash": []}
    for r in range(rounds):
        for tag in ("mlx", "flash") if r % 2 == 0 else ("flash", "mlx"):
            mx.synchronize()
            start = time.perf_counter()
            y = run(tag == "flash")
            mx.eval(y)
            mx.synchronize()
            times[tag].append(round(1000 * (time.perf_counter() - start), 3))
            del y
    for tag, values in times.items():
        print(tag, "ms", values, "median", statistics.median(values))
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Optional local q/k/v safetensors file")
    p.add_argument("--rounds", type=int, choices=[2, 4, 6, 8], default=4)
    opts = p.parse_args()
    with exclusive():
        paths.check_idle()
        if mx.__version__ != "0.32.5" or mx.device_info()["device_name"] != "Apple M4":
            raise RuntimeError("Expected the M4 and MLX 0.32.5 test configuration")
        mx.set_cache_limit(256 << 20)
        if opts.input:
            if opts.input.suffix != ".safetensors":
                p.error("Expected a .safetensors input")
            data = mx.load(str(opts.input))
        else:
            mx.random.seed(42)
            data = {
                key: mx.random.normal((1, 56, 13641, 128)).astype(mx.bfloat16)
                for key in ("q", "k", "v")
            }
        compare(data, opts.rounds)


if __name__ == "__main__":
    main()
