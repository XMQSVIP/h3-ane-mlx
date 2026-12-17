"""动态行数 H3 的 QK 归一化、旋转和布局。保留原 BF16 舍入点与完整注意力。"""

from functools import lru_cache

import mlx.core as mx

SOURCE = r"""
    const uint tid=thread_position_in_grid.x;
    const uint lane=thread_index_in_simdgroup;
    const uint p=tid/32;
    const uint token=p/56;
    const uint head=p%56;
    const uint base=p*384+4*lane;
    const uint dst=(HEADFIRST?(head*ROWS+token):p)*128+4*lane;
    const uint mate=lane<12 ? lane+12 : (lane<24 ? lane-12 : lane);
    const uint trig=token*96+(lane%12)*4;
    const bfloat4 c=bfloat4(*((const device float4*)(cs+trig)));
    const bfloat4 s=bfloat4(*((const device float4*)(sn+trig)));
    const bfloat4 v0=*((const device bfloat4*)(z+base+256));
    *((device bfloat4*)(vo+dst))=v0;
    #pragma clang loop unroll(full)
    for(uint is_k=0;is_k<2;is_k++){
        float4 row=float4(*((const device bfloat4*)(z+base+128*is_k)));
        float norm=0.0f;
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++)norm+=row[i]*row[i];
        norm=metal::precise::rsqrt(simd_sum(norm)*(1.0f/128.0f)+1.0e-5f);
        bfloat4 w=*((const device bfloat4*)((is_k?wk:wq)+lane*4));
        bfloat4 u=bfloat4(row*norm)*w;
        bfloat4 pair=bfloat4(simd_shuffle(float4(u),ushort(mate)));
        if(lane<12)pair=-pair;
        bfloat4 lhs=bfloat4(float4(u)*float4(c));
        bfloat4 rhs=bfloat4(float4(pair)*float4(s));
        bfloat4 res=lane<24 ? bfloat4(float4(lhs)+float4(rhs)) : u;
        *((device bfloat4*)((is_k?ko:qo)+dst))=res;
    }
"""


@lru_cache(None)
def make_kernel():
    return mx.fast.metal_kernel(
        name="h3_m4_norm_rope_128",
        input_names=["z", "wq", "wk", "cs", "sn"],
        output_names=["qo", "ko", "vo"],
        header="#include <metal_simdgroup>\nusing namespace metal;",
        source=SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def fused(z, wq, wk, cos, sin, headfirst=False):
    rows = z.shape[1]
    assert (
        z.shape == (1, rows, 56, 3, 128)
        and z.dtype == wq.dtype == wk.dtype == mx.bfloat16
    )
    assert (
        wq.shape == wk.shape == (128,)
        and cos.shape == sin.shape == (rows, 96)
        and cos.dtype == sin.dtype == mx.float32
    )
    shape = (1, 56, rows, 128) if headfirst else (1, rows, 56, 128)
    out = make_kernel()(
        inputs=[z, wq, wk, cos, sin],
        grid=(rows * 56 * 32, 1, 1),
        threadgroup=(128, 1, 1),
        template=[("HEADFIRST", int(headfirst)), ("ROWS", rows)],
        output_shapes=[shape] * 3,
        output_dtypes=[mx.bfloat16] * 3,
    )
    return tuple(out) if headfirst else tuple(v.transpose(0, 2, 1, 3) for v in out)


ADA_SOURCE = r"""
    const uint t=thread_position_in_grid.x;
    const uint row=t/1344;
    const uint m=uint(idx[row])*1344+t%1344;
    const bfloat4 a=*((const device bfloat4*)x+t);
    const bfloat4 s=*((const device bfloat4*)table+m);
    bfloat4 res;
    if (RESIDUAL) {
        const bfloat4 y=*((const device bfloat4*)aux+t);
        const bfloat4 v=bfloat4(float4(s)*float4(y));
        res=bfloat4(float4(a)+float4(v));
    } else {
        const bfloat4 shift=*((const device bfloat4*)aux+m);
        const bfloat4 scale=bfloat4(float4(s)+1.0f);
        const bfloat4 v=bfloat4(float4(a)*float4(scale));
        res=bfloat4(float4(v)+float4(shift));
    }
    *((device bfloat4*)out+t)=res;
"""


@lru_cache(None)
def ada_kernel():
    return mx.fast.metal_kernel(
        name="h3_row_adaln",
        input_names=["x", "idx", "table", "aux"],
        output_names=["out"],
        source=ADA_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def row(x, idx, table, aux, residual=False):
    rows = x.shape[1]
    assert (
        x.shape == (1, rows, 5376)
        and x.dtype == table.dtype == aux.dtype == mx.bfloat16
    )
    assert idx.size == rows and idx.dtype in (mx.int32, mx.uint32)
    assert table.ndim == 2 and table.shape[1] == 5376
    assert aux.shape == (x.shape if residual else table.shape)
    return ada_kernel()(
        inputs=[x, idx, table, aux],
        grid=(rows * 1344, 1, 1),
        threadgroup=(128, 1, 1),
        template=[("RESIDUAL", int(residual))],
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
