// Native Core ML bridge. All buffers are FP16. Calls are synchronous on one worker thread.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <time.h>
#include <string.h>
static MLModel *models[36];
static double stamp(void) {return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;}
static int fail(NSString *stage, NSError *error) {
    NSLog(@"H3 FFN %@ %@",stage,error);
    return 0;
}
int prepare(int k, const char *folder) {
    if (k<0 || k>=36) return 0;
    if (models[k]) return 1;
    @autoreleasepool {
        NSError *err=nil;
        NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:folder] isDirectory:YES];
        MLModelConfiguration *cfg=[MLModelConfiguration new];
        cfg.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
        MLModel *m=[MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if(!m) return fail(@"load",err);
        models[k]=m;
        return 1;
    }
}
void unload(int k) { if (k>=0 && k<36) models[k]=nil; }
int predict(int k, int count, const uint16_t *in, uint16_t *out, double *timestamps) {
    const int C=2048, S=1797;
    if (k<0 || k>=36 || !models[k] || count<1 || count>8) return 0;
    for(int f=0;f<count;++f) @autoreleasepool {
        NSError *err=nil;
        MLMultiArray *a=[[MLMultiArray alloc] initWithDataPointer:(void *)(in+f*C*S)
            shape:@[@1,@(C),@1,@(S)] dataType:MLMultiArrayDataTypeFloat16
            strides:@[@(C*S),@(S),@(S),@1] deallocator:^(void *unused){} error:&err];
        if (!a) return fail(@"input",err);
        MLDictionaryFeatureProvider *arg=[[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"act":a} error:&err];
        if(!arg) return fail(@"feature",err);
        timestamps[2*f]=stamp();
        id<MLFeatureProvider> res=[models[k] predictionFromFeatures:arg error:&err];
        timestamps[2*f+1]=stamp();
        if (!res) return fail(@"predict",err);
        MLMultiArray *v=[res featureValueForName:@"proj"].multiArrayValue;
        if(!v || v.dataType!=MLMultiArrayDataTypeFloat16 ||
            ![v.shape isEqualToArray:@[@1,@(C),@1,@(S)]]) return fail(@"type",err);
        [v getBytesWithHandler:^(const void *bytes,NSInteger size) {
            const uint16_t *src=(const uint16_t *)bytes;
            NSInteger cstride=v.strides[1].integerValue, sstride=v.strides[3].integerValue;
            uint16_t *dst=out+f*C*S;
            for(int c=0;c<C;c++) {
                if(sstride==1) memcpy(dst+c*S,src+c*cstride,2*S);
                else for(int s=0;s<S;s++) dst[c*S+s]=src[c*cstride+s*sstride];
            }
        }];
    }
    return 1;
}
double clock_now(void) {return stamp();}
