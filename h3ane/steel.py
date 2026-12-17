"""Shape-specific Q6 projection using the active MLX installation's Metal headers."""

import re
from functools import lru_cache
from pathlib import Path

import mlx.core as mx


@lru_cache(maxsize=1)
def steel_header(standalone=False):
    """Resolve the installed Steel headers locally. No vendored kernel code."""
    include = Path(mx.__file__).parent / "include"
    directory = include / "mlx/backend/metal/kernels"
    seen = set() if standalone else {directory / "complex.h", directory / "bf16.h"}

    def expand(file):
        if file in seen:
            return ""
        seen.add(file)
        return re.sub(
            r'^#include "([^"]+)"',
            lambda m: expand(include / m[1]),
            file.read_text().replace("#pragma once", ""),
            flags=re.M,
        )

    src = "#include <metal_stdlib>\n"
    for name in ("complex.h", "steel/gemm/mma.h", "steel/gemm/loader.h"):
        src += expand(directory / name) + "\n"
    q = (directory / "quantized.h").read_text()

    # Keep only scalar packing, dequantization, the tile loader and QMM-T.
    def part(first, last):
        start = q.rindex("template <", 0, q.index(first))
        end = q.rindex("template <", 0, q.index(last))
        return q[start:end]

    src += q[: q.index("template <typename T, typename U, int values_per_thread")]
    src += part("inline void dequantize(", "METAL_FUNC void qmv_quad_impl(")
    src += part("METAL_FUNC void qmm_t_impl(", "METAL_FUNC void qmm_n_impl(")
    return src


@lru_cache(maxsize=12)
def kernel(m, k, n, bm, bn):
    assert (bm, bn) in [(64, 32), (64, 64), (32, 32)]
    assert k % 64 == 0 and n % bn == 0
    constants = f"\nconstant int K_={k}, N_={n}, M_={m};\n"
    body = f"""
        threadgroup bfloat xt[{bm}*40];
        threadgroup bfloat wt[{bn}*40];
        qmm_t_impl<bfloat,64,6,true,bfloat,{bm},32,{bn}>(
            w,sc,bias,x,y,xt,wt,K_,N_,M_,K_,
            threadgroup_position_in_grid,thread_index_in_threadgroup,
            simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
    """
    return mx.fast.metal_kernel(
        name=f"h3_q6_{m}_{k}_{n}_{bm}_{bn}",
        header=steel_header() + constants,
        input_names=["w", "sc", "bias", "x"],
        output_names=["y"],
        source=body,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def project(base, x, bm=64, bn=32):
    batch, m, k = x.shape
    n = base.weight.shape[0]
    assert batch == 1 and (k, n) in [
        (5376, 21504),
        (5376, 28672),
        (14336, 5376),
        (7168, 5376),
    ]
    assert x.dtype == mx.bfloat16 and (base.bits, base.group_size, base.mode) == (
        6,
        64,
        "affine",
    )
    assert base.weight.shape == (n, k * 3 // 16) and base.weight.dtype == mx.uint32
    assert base.scales.shape == base.biases.shape == (n, k // 64)
    assert base.scales.dtype == base.biases.dtype == mx.bfloat16 and "bias" not in base
    return kernel(m, k, n, bm, bn)(
        inputs=[base.weight, base.scales, base.biases, x],
        grid=(n // bn * 32, ((m + bm - 1) // bm) * 2, 2),
        threadgroup=(32, 2, 2),
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
