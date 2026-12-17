"""M4 dense attention for the verified Standard H3 five-second shape.

K and V share a 64-query tile across eight SIMD groups. The online softmax
retains every key and uses float32 score and output accumulators.
"""

from functools import lru_cache

import mlx.core as mx

HEADER = """
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
using namespace metal;
"""

SOURCE = r"""
    constexpr uint P=128, NC=BK/8, NTHREADS=(BQ/8)*32;
    using Mat=simdgroup_matrix<float,8,8>;
    threadgroup bfloat key[BK*P], val[BK*P];
    const uint tid=thread_index_in_threadgroup, lane=thread_index_in_simdgroup;
    const uint iy=((lane>>1)&3) | ((lane>>2)&4);
    const uint ix=((lane&1)<<1) | ((lane>>1)&4);
    const uint h=threadgroup_position_in_grid.y, base=h*L*128;
    const uint row=threadgroup_position_in_grid.x*BQ+simdgroup_index_in_threadgroup*8+iy;
    const uint qoff=base+min(row,uint(L-1))*128+ix;
    // Each SIMD group owns eight query rows and keeps their running
    // outputs in registers across the entire key sequence.
    Mat acc[16];
    bfloat2 qr[16];
    #pragma clang loop unroll(full)
    for(uint i=0;i<16;i++){
        qr[i]=*((device const bfloat2*)(q+qoff+8*i));
        acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    constexpr float scale=0.08838834764831845f*M_LOG2E_F;
    float prev=-FLT_MAX, denom=0.f;
    for(uint off=0; off<L; off+=BK){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint packet=tid;packet<BK*16;packet+=NTHREADS){
            const uint r=packet/16, d=(packet%16)*8;
            const uint idx=base+min(off+r,uint(L-1))*128+d;
            *((threadgroup uint4*)(key+r*P+d))=*((device const uint4*)(k+idx));
            *((threadgroup uint4*)(val+r*P+d))=*((device const uint4*)(v+idx));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Mat score[NC];
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++)score[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        #pragma clang loop unroll(full)
        for(uint i=0;i<16;i++){
            Mat a;
            a.thread_elements()[0]=float(qr[i][0]);
            a.thread_elements()[1]=float(qr[i][1]);
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                Mat b;
                uint kp=(8*j+ix)*P+8*i+iy;
                b.thread_elements()[0]=float(key[kp]);
                b.thread_elements()[1]=float(key[kp+P]);
                simdgroup_multiply_accumulate(score[j],a,b,score[j]);
            }
        }
        // Exclude clamped loads in the final key tile. The maximum is
        // invariant under reordering for finite input. Preserve MLX's
        // reduction order for the probability sum (which is not).
        float maxval=prev;
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++){
            uint col=off+8*j+ix;
            float x=col<L ? score[j].thread_elements()[0]*scale:-FLT_MAX;
            float y=col+1<L ? score[j].thread_elements()[1]*scale:-FLT_MAX;
            score[j].thread_elements()[0]=x;
            score[j].thread_elements()[1]=y;
            maxval=max(maxval,max(x,y));
        }
        maxval=max(maxval,simd_shuffle_xor(maxval,ushort(1)));
        maxval=max(maxval,simd_shuffle_xor(maxval,ushort(8)));
        const float rescale=fast::exp2(prev-maxval);
        float sum=0.f;
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++){
            float x=fast::exp2(score[j].thread_elements()[0]-maxval);
            float y=fast::exp2(score[j].thread_elements()[1]-maxval);
            score[j].thread_elements()[0]=x;
            score[j].thread_elements()[1]=y;
            float a=x+y;
            a+=simd_shuffle_xor(a,ushort(1));
            a+=simd_shuffle_xor(a,ushort(8));
            sum+=a;
        }
        denom=fma(denom,rescale,sum);
        prev=maxval;
        #pragma clang loop unroll(full)
        for(uint i=0;i<16;i++){
            acc[i].thread_elements()[0]*=rescale;
            acc[i].thread_elements()[1]*=rescale;
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                Mat b;
                const uint vp=(j*8+iy)*P+8*i+ix;
                b.thread_elements()[0]=float(val[vp]);
                b.thread_elements()[1]=float(val[vp+1]);
                simdgroup_multiply_accumulate(acc[i],score[j],b,acc[i]);
            }
        }
    }
    if(row<L){
        const uint dst=(row*H+h)*128+ix;
        #pragma clang loop unroll(full)
        for(uint i=0;i<16;i++){
            float2 result=float2(acc[i].thread_elements()[0],acc[i].thread_elements()[1])/denom;
            *((device bfloat2*)(out+dst+8*i))=bfloat2(result);
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="h3_m4_attention_64_16",
        header=HEADER,
        source=SOURCE,
        input_names=["q", "k", "v"],
        output_names=["out"],
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def dense(q, k, v, scale):
    """Return the token-major layout consumed by the output projection."""
    if (
        q.shape != k.shape
        or q.shape != v.shape
        or q.shape != (1, 56, 13641, 128)
        or not (q.dtype == k.dtype == v.dtype == mx.bfloat16)
        or scale != 128**-0.5
    ):
        raise ValueError(
            "Expected full BF16 H3 attention with 56 heads and 13,641 rows"
        )
    _, heads, rows, dim = q.shape
    return _kernel()(
        inputs=[q, k, v],
        template=[("BQ", 64), ("BK", 16), ("L", rows), ("H", heads)],
        grid=(((rows + 63) // 64) * 256, heads, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, heads, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
