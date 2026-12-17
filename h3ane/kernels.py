import functools

import mlx.core as mx
from mlx import nn

HEADER = r"""
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
using namespace metal;
"""
LORA = r"""
    const uint RK = v_shape[1];
    const uint lane=thread_index_in_simdgroup;
    const uint id=simdgroup_index_in_threadgroup;
    const uint ly=((lane>>1)&3) | ((lane>>2)&4);
    const uint lx=((lane&1)<<1) | ((lane>>1)&4);
    const uint row0=threadgroup_position_in_grid.y*TM*8+ly;
    const uint col0=(threadgroup_position_in_grid.x*NS+id)*TN*8+lx;
    using Mat = simdgroup_matrix<float,8,8>;
    Mat sums[TM][TN];
    #pragma clang loop unroll(full)
    for (int i=0;i<TM;++i) {
        #pragma clang loop unroll(full)
        for (int j=0;j<TN;++j) sums[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    #pragma clang loop unroll(full)
    for (int t=0;t<KPAD;t+=8) {
        Mat l[TM],r[TN];
        #pragma clang loop unroll(full)
        for (int i=0;i<TM;++i) {
            uint off=min(row0+8*i,uint(ROWS-1))*RK+t+lx;
            l[i].thread_elements()[0]=t+lx<RK ? float(u[off]):0.f;
            // For odd ranks the second lane of the last pair is padding.
            l[i].thread_elements()[1]=t+lx+1<RK ? float(u[off+1]):0.f;
        }
        #pragma clang loop unroll(full)
        for (int j=0;j<TN;++j) {
            uint off=(col0+8*j)*RK+t+ly;
            r[j].thread_elements()[0]=t+ly<RK ? float(v[off]):0.f;
            r[j].thread_elements()[1]=t+ly<RK ? float(v[off+RK]):0.f;
        }
        #pragma clang loop unroll(full)
        for(int i=0;i<TM;++i) {
            #pragma clang loop unroll(full)
            for(int j=0;j<TN;++j)
                simdgroup_multiply_accumulate(sums[i][j],l[i],r[j],sums[i][j]);
        }
    }
    #pragma clang loop unroll(full)
    for(int i=0;i<TM;++i) {
        const uint row=row0+i*8;
        if(row<ROWS) {
            #pragma clang loop unroll(full)
            for(int j=0;j<TN;++j) {
                uint off=row*DOUT+col0+j*8;
                bfloat2 delta=bfloat2(float2(sums[i][j].thread_elements()[0],sums[i][j].thread_elements()[1]));
                *((device bfloat2*)(y+off))=*((const device bfloat2*)(base+off))+delta;
            }
        }
    }
"""


@functools.lru_cache(None)
def lora_kernel():
    return mx.fast.metal_kernel(
        name="h3mla_dynamic_odd_safe",
        input_names=["base", "u", "v"],
        output_names=["y"],
        header=HEADER,
        source=LORA,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def rank_add(base, u, v, cfg=(2, 4, 4)):
    tm, tn, ns = cfg
    n, k = v.shape
    m = base.size // n
    assert (
        base.shape[-1] == n
        and u.shape == (*base.shape[:-1], k)
        and n % (tn * 8 * ns) == 0
    )
    assert base.dtype == u.dtype == v.dtype == mx.bfloat16 and 1 <= k <= 32
    return lora_kernel()(
        inputs=[base, u, v],
        grid=(32 * (n // (tn * 8)), (m + tm * 8 - 1) // (tm * 8), 1),
        threadgroup=(32 * ns, 1, 1),
        template=list(
            zip(
                ["TM", "TN", "NS", "ROWS", "DOUT", "KPAD"],
                [tm, tn, ns, m, n, (k + 7) // 8 * 8],
                strict=True,
            )
        ),
        output_shapes=[base.shape],
        output_dtypes=[base.dtype],
    )[0]


@functools.lru_cache(None)
def silu_table():
    # 以 BF16 原始位模式查表。由当前 MLX 计算每一种输入，无插值、无近似。
    x = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
    table = nn.silu(x)
    mx.eval(table)
    return table


# 两个 8x8 输出片段分别来自 gate 和 value，在相同 lane 中相乘。
LOOP = r"""
    const uint rk = v_shape[1];
    Mat delta[PM][2*HALF];
    #pragma clang loop unroll(full)
    for(int i=0;i<PM;i++)
        for(int j=0;j<2*HALF;j++)
            delta[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    #pragma clang loop unroll(full)
    for(uint t=0;t<KPAD;t+=8) {
        Mat left[PM],right[2*HALF];
        #pragma clang loop unroll(full)
        for(int i=0;i<PM;i++) {
            uint off=min(row0+8*i,uint(ROWS-1))*rk+t+lx;
            left[i].thread_elements()[0]=t+lx<rk   ? float(u[off]) : 0.0f;
            left[i].thread_elements()[1]=t+lx+1<rk ? float(u[off+1]) : 0.0f;
        }
        #pragma clang loop unroll(full)
        for(int j=0;j<2*HALF;j++) {
            uint off=(col0+8*(j%HALF)+(j/HALF)*DOUT)*rk+t+ly;
            right[j].thread_elements()[0]=t+ly<rk ? float(v[off]) : 0.0f;
            right[j].thread_elements()[1]=t+ly<rk ? float(v[off+rk]) : 0.0f;
        }
        #pragma clang loop unroll(full)
        for(int i=0;i<PM;i++)
            for(int j=0;j<2*HALF;j++)
                simdgroup_multiply_accumulate(delta[i][j],left[i],right[j],delta[i][j]);
    }
"""
WRITE = r"""
    #pragma clang loop unroll(full)
    for(int i=0;i<PM;i++) {
        const uint row=row0+8*i;
        if(row<ROWS) {
            #pragma clang loop unroll(full)
            for(int j=0;j<HALF;j++) {
                const uint pos=row*DOUT+col0+8*j;
                const uint idx=pos+row*DOUT;
                #pragma clang loop unroll(full)
                for(int z=0;z<2;z++) {
                    bfloat gate=bfloat(@MAIN0@)+bfloat(@DELTA0@);
                    bfloat val=bfloat(@MAIN1@)+bfloat(@DELTA1@);
                    dest[pos+z]=lut[as_type<ushort>(gate)]*val;
                }
            }
        }
    }
"""
TAIL = r"""
    constexpr int PM=TM;
    constexpr int HALF=TN;
    using Mat = simdgroup_matrix<float,8,8>;
    const uint lane=thread_index_in_simdgroup;
    const uint ly=((lane>>1)&3) | ((lane>>2)&4);
    const uint lx=((lane&1)<<1) | ((lane>>1)&4);
    const uint row0=threadgroup_position_in_grid.y*PM*8+ly;
    const uint col0=(threadgroup_position_in_grid.x*NS+simdgroup_index_in_threadgroup)*HALF*8+lx;
"""


@functools.lru_cache(None)
def gate_join(inline):
    src = TAIL + (LOOP if inline else "") + WRITE
    for j, offset in enumerate(["", "+DOUT"]):
        mat = "[i][j" + ("+HALF" if j else "") + "].thread_elements()[z]"
        buf = "idx+z" + offset
        pick = f"(row<SPLIT?bfloat(float(front[{buf}])):back[{buf}-2*SPLIT*DOUT])"
        src = src.replace("@MAIN%d@" % j, pick)
        src = src.replace("@DELTA%d@" % j, "delta" + mat if inline else f"part[{buf}]")
    return mx.fast.metal_kernel(
        name="h3_pair_gate_" + str(int(inline)),
        input_names=["front", "back"] + (["u", "v"] if inline else ["part"]) + ["lut"],
        output_names=["dest"],
        source=src,
        header=HEADER,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@functools.lru_cache(None)
def qkv_join():
    old = "*((const device bfloat2*)(base+off))+delta"
    assert LORA.count(old) == 1
    new = "(row<SPLIT ? bfloat2(float2(*((const device half2*)(front+off)))) : *((const device bfloat2*)(back+off-SPLIT*DOUT)))+delta"
    return mx.fast.metal_kernel(
        name="h3_pair_qkv",
        input_names=["front", "back", "u", "v"],
        output_names=["y"],
        source=LORA.replace(old, new),
        header=HEADER,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def join(head, tail, u, v, activate):
    rows = u.shape[1]
    split, n = head.shape
    rank = v.shape[1]
    assert tail.shape == (1, rows - split, n) and u.shape == (1, rows, rank)
    assert head.dtype == mx.float16 and tail.dtype == u.dtype == v.dtype == mx.bfloat16
    inline = rank <= 32
    args = [head, tail] + ([u, v] if inline else [u @ v.T])
    if activate:
        assert n == 28672
        kernel = gate_join(inline)
        args += [silu_table()]
        tn, out = 2, 14336
    else:
        assert n == 21504
        if not inline:
            return (
                mx.concatenate([head.astype(mx.bfloat16)[None], tail], axis=1)
                + args[-1]
            )
        kernel = qkv_join()
        tn, out = 4, 21504
    return kernel(
        inputs=args,
        template=[
            ("TM", 2),
            ("TN", tn),
            ("NS", 4),
            ("ROWS", rows),
            ("DOUT", out),
            ("SPLIT", split),
            ("KPAD", 8 * ((rank + 7) // 8)),
        ],
        grid=(128 * (out // (8 * tn * 4)), (rows + 15) // 16, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, out)],
        output_dtypes=[mx.bfloat16],
    )[0]
