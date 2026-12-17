"""Fused H3 projections. Only the 22-frame M4 recipe has been profiled.

The packed weights stay in the installed Q6 layout. Every 128-thread group
computes a 64 x 64 output tile, consuming 32 input channels per iteration.
"""

from functools import lru_cache

import mlx.core as mx

from .steel import steel_header

BODY = r"""
    constexpr uint LD=40;
    uint tid=thread_index_in_threadgroup;
    uint sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
    uint y0=threadgroup_position_in_grid.y*64,x0=threadgroup_position_in_grid.x*64;
    threadgroup bfloat aa[64*LD], bb[64*LD];
    using Out=mlx::steel::BlockMMA<bfloat,bfloat,64,64,32,2,2,false,true,LD,LD,float>;
    Out out(sg,lane);
    for(uint j=0;j<K;j+=32){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint i=tid; i<512; i+=128){
            uint r=i/8, off=4*(i%8);
            uint arow=min(uint(M-1),y0+r);
            auto act=*((device const bfloat4*)(x+arow*K+j+off));
            *((threadgroup bfloat4*)(aa+r*LD+off))=act;
        }
        // Two threads per weight row. Read exactly three 32-bit words,
        // then form four 24-bit groups of four adjacent 6-bit lanes.
        uint r=tid/2, off=tid%2*16;
        uint g=(x0+r)*(K/64)+(j>>6);
        float s=float(sc[g]),b=float(bias[g]);
        device const uint *p=w+((x0+r)*(K/16)+(j+off)/16)*3;
        uint a=p[0], c=p[1], d=p[2];
        uint4 groups=uint4(a, (a>>24)|(c<<8), (c>>16)|(d<<16),d>>8);
        threadgroup bfloat4* dst=(threadgroup bfloat4*)(bb+r*LD+off);
        #pragma clang loop unroll(full)
        for(uint u=0;u<4;u++){
            uint4 codes=(uint4(groups[u])>>uint4(0,6,12,18))&63u;
            dst[u]=bfloat4(fma(float4(codes),float4(s),float4(b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk=0;kk<32;kk+=8){
            out.Atile.template load<bfloat,2,1,LD,1>(aa+out.As_offset+kk);
            out.Btile.template load<bfloat,1,2,1,LD>(bb+out.Bs_offset+kk);
            mlx::steel::tile_matmad(out.Ctile,out.Atile,out.Btile,out.Ctile);
        }
    }
"""
END = r"""
    if(y0+64<=M)out.store_result(y+y0*N+x0,N);
    else out.store_result_safe(y+y0*N+x0,N,short2(64,M-y0));
"""
EXTRA = r"""
    const uint rk=up_shape[1];
    // Preserve the BF16 rounding point before applying the low-rank update.
    // The shared activation and weight tiles can now hold the padded adapter.
    bfloat2 value[16];
    #pragma clang loop unroll(full)
    for(uint t=0;t<16;t++){
        value[t]=bfloat2(out.Ctile.val_frags[t]);
    }
    out.Ctile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(uint i=tid; i<2048; i+=128){
        uint r=i/32, off=i%32;
        uint arow=min(uint(M-1),y0+r);
        aa[r*LD+off]=off<rk ? low[arow*rk+off]:bfloat(0);
        bb[r*LD+off]=off<rk ? up[(x0+r)*rk+off]:bfloat(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out.mma(aa,bb);
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        uint row=y0+out.sm+16*i;
        if (row>=M) continue;
        uint g=uint(idx[row])*N;
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint col=x0+out.sn+16*j;
            bfloat2 mix=value[4*i+j]+bfloat2(out.Ctile.frag_at(i,j));
            bfloat2 mult=*((device const bfloat2*)(gate+g+col));
            bfloat2 prev=*((device const bfloat2*)(res+row*N+col));
            bfloat2 delta=bfloat2(float2(mult)*float2(mix));
            *((device bfloat2*)(y+row*N+col))=bfloat2(float2(prev)+float2(delta));
        }
    }
"""


@lru_cache(maxsize=2)
def _kernel(fused):
    inputs = ["w", "sc", "bias", "x"]
    if fused:
        inputs += ["low", "up", "res", "idx", "gate"]
    return mx.fast.metal_kernel(
        name="h3_packed_q6_" + ("residual" if fused else "base"),
        header=steel_header(),
        source=BODY + (EXTRA if fused else END),
        input_names=inputs,
        output_names=["y"],
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def project(base, x, *, residual=None):
    """The caller verifies modulation indices once per step, as in attention.row."""
    batch, m, k = x.shape
    n = base.weight.shape[0]
    assert batch == 1 and (m, k, n) in {
        (1197, 5376, 21504),
        (1197, 5376, 28672),
        (2541, 7168, 5376),
        (2541, 14336, 5376),
    }
    assert (base.bits, base.group_size, base.mode) == (
        6,
        64,
        "affine",
    ) and "bias" not in base
    assert (
        base.weight.dtype == mx.uint32
        and x.dtype == base.scales.dtype == base.biases.dtype == mx.bfloat16
    )
    assert base.weight.shape == (
        n,
        k * 3 // 16,
    ) and base.scales.shape == base.biases.shape == (n, k // 64)
    args = [base.weight, base.scales, base.biases, x]
    if residual is not None:
        low, up, skip, idx, gate = residual
        assert n == 5376 and up.ndim == 2
        rank = up.shape[1]
        assert 1 <= rank <= 32 and up.shape == (n, rank) and low.shape == (1, m, rank)
        assert skip.shape == (1, m, n) and gate.ndim == 2 and gate.shape[1] == n
        assert idx.size == m and idx.dtype in (mx.int32, mx.uint32)
        assert low.dtype == up.dtype == skip.dtype == gate.dtype == mx.bfloat16
        args.extend(residual)
    return _kernel(residual is not None)(
        inputs=args,
        grid=(n // 64 * 32, ((m + 63) // 64) * 2, 2),
        threadgroup=(32, 2, 2),
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.bfloat16],
        template=[("M", m), ("K", k), ("N", n)],
    )[0]
