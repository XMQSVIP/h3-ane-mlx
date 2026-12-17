// Decode groups of 64 affine Q6 weights into the FP16 input used by Core ML.
// Input and output buffers have separate owners. A worker receives complete groups.
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <string.h>

static inline float bf(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f,&u,sizeof(f));
    return f;
}
static inline float16x4_t unpack4(uint32x4_t codes,float32x4_t scale,float32x4_t bias) {
    float32x4_t f=vaddq_f32(vmulq_f32(vcvtq_f32_u32(codes),scale),bias);
    uint16x4_t rounded=vreinterpret_u16_bf16(vcvt_bf16_f32(f));
    return vcvt_f16_f32(vreinterpretq_f32_u32(vshll_n_u16(rounded,16)));
}
static inline void decode16(const uint8_t *q,float32x4_t s,float32x4_t b,float16_t *dst) {
    uint8x16_t raw=vdupq_n_u8(0);
    memcpy(&raw,q,12);
    const uint8x16_t idx={0,0,1,2,3,3,4,5,6,6,7,8,9,9,10,11};
    const int8x16_t shift={0,-6,-4,-2,0,-6,-4,-2,0,-6,-4,-2,0,-6,-4,-2};
    uint8x16_t lo=vshlq_u8(vqtbl1q_u8(raw,idx),shift);
    uint8x16_t hi=vshlq_u8(vqtbl1q_u8(raw,vaddq_u8(idx,vdupq_n_u8(1))),vaddq_s8(shift,vdupq_n_s8(8)));
    uint8x16_t v=vandq_u8(vorrq_u8(hi,lo),vdupq_n_u8(63));
    uint16x8_t a=vmovl_u8(vget_low_u8(v)),c=vmovl_high_u8(v);
    vst1q_f16(dst,vcombine_f16(unpack4(vmovl_u16(vget_low_u16(a)),s,b),unpack4(vmovl_high_u16(a),s,b)));
    vst1q_f16(dst+8,vcombine_f16(unpack4(vmovl_u16(vget_low_u16(c)),s,b),unpack4(vmovl_high_u16(c),s,b)));
}
void stage(const uint8_t *q,const uint16_t *sc,const uint16_t *bs,float16_t *out,size_t groups,int parts) {
    dispatch_apply((size_t)parts,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t job) {
        size_t start=groups*job/parts, end=groups*(job+1)/parts;
        for(size_t i=start;i<end;++i) {
            float32x4_t s=vdupq_n_f32(bf(sc[i])), b=vdupq_n_f32(bf(bs[i]));
            for(int k=0;k<4;++k)decode16(q+i*48+12*k,s,b,out+i*64+16*k);
        }
    });
}
