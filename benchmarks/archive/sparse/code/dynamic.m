// A single synchronous Core ML prediction, on the existing ANE worker thread.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <time.h>
#include <string.h>
#include <arm_neon.h>
static MLModel *models[16];
static double stamp(void){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;}
static int failure(NSString *s,NSError *e){NSLog(@"H3 FFN %@ %@",s,e);return 0;}
int load_ff(int k,const char *path){
    if(k<0||k>=16||!path)return 0;
    @autoreleasepool{
        MLModelConfiguration *cfg=[MLModelConfiguration new];
        cfg.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
        NSError *err=nil;
        NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path] isDirectory:YES];
        models[k]=[MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        return models[k]?1:failure(@"load",err);
    }
}
void release_ff(int k){if(k>=0 && k<16)models[k]=nil;}
int forward_ff(int k,int m,const uint16_t **args,uint16_t *out,double *tm){
    if(k<0||k>=16||!models[k]||m!=1797||!args||!out||!tm)return 0;
    @autoreleasepool{
        NSError *err=nil;
        NSArray *keys=@[@"act",@"w1",@"w2",@"b1",@"b2"];
        const int rows[]={m,16384,2048,1,1};
        const int cols[]={2048,2048,8192,16384,2048};
        NSMutableDictionary *inputs=[NSMutableDictionary dictionary];
        for(int i=0;i<5;++i){
            int r=rows[i],d=cols[i];
            if(!args[i])return 0;
            MLMultiArray *a=[[MLMultiArray alloc] initWithDataPointer:(void*)args[i]
                shape:@[@1,@1,@(r),@(d)] dataType:MLMultiArrayDataTypeFloat16
                strides:@[@(r*d),@(r*d),@(d),@1] deallocator:^(void *p){} error:&err];
            if(!a)return failure(@"input",err);
            inputs[keys[i]]=a;
        }
        MLDictionaryFeatureProvider *x=[[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&err];
        if(!x)return failure(@"features",err);
        tm[0]=stamp();
        id<MLFeatureProvider> result=[models[k] predictionFromFeatures:x error:&err];
        tm[1]=stamp();
        if(!result)return failure(@"inference",err);
        MLMultiArray *v=[result featureValueForName:@"proj"].multiArrayValue;
        if(!v||v.dataType!=MLMultiArrayDataTypeFloat16||![v.shape isEqualToArray:@[@1,@1,@(m),@2048]])return 0;
        __block int ok=0;
        [v getBytesWithHandler:^(const void *bytes,NSInteger size){
            const uint16_t *src=bytes;
            NSInteger rs=v.strides[2].integerValue,cs=v.strides[3].integerValue;
            if(!src||rs<=0||cs<=0||size<2*((m-1)*rs+2047*cs+1))return;
            if(cs==1 && rs==2048) memcpy(out,src,2*m*2048);
            else for(int i=0;i<m;++i)
                for(int j=0;j<2048;++j)out[i*2048+j]=src[i*rs+j*cs];
            ok=1;
        }];
        if(!ok)return 0;
        uint16x8_t peak=vdupq_n_u16(0);
        for(int t=0;t<m*2048;t+=8)peak=vmaxq_u16(peak,vandq_u16(vld1q_u16(out+t),vdupq_n_u16(32767)));
        tm[2]=stamp();
        return vmaxvq_u16(peak)<0x7c00?1:-1;
    }
}
