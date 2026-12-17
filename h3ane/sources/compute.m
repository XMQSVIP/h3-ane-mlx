// Native Core ML bridge. Input and output arrays are FP16. Calls are synchronous on one worker thread.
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
static MLMultiArray *input(const uint16_t *ptr,int rows,int d,NSError **e) {
    return [[MLMultiArray alloc] initWithDataPointer:(void*)ptr shape:@[@1,@1,@(rows),@(d)]
        dataType:MLMultiArrayDataTypeFloat16 strides:@[@(rows*d),@(rows*d),@(d),@1]
        deallocator:^(void *unused){} error:e];
}
int matmul(int k,int m,int d,int n,const uint16_t *x,const uint16_t *w,uint16_t *out,double *times) {
    if(k<0||k>=36||!models[k]||m<=0||d<=0||n<=0)return 0;
    @autoreleasepool {
        NSError *err=nil;
        MLMultiArray *a=input(x,m,d,&err);
        if(!a) return fail(@"act",err);
        MLMultiArray *b=input(w,n,d,&err);
        if(!b) return fail(@"wt",err);
        MLDictionaryFeatureProvider *arg=[[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"act":a,@"wt":b} error:&err];
        if(!arg) return fail(@"feature",err);
        times[0]=stamp();
        id<MLFeatureProvider> res=[models[k] predictionFromFeatures:arg error:&err];
        times[1]=stamp();
        if(!res) return fail(@"predict",err);
        if (res.featureNames.count != 1) return fail(@"outputs",err);
        MLMultiArray *v=[res featureValueForName:res.featureNames.anyObject].multiArrayValue;
        if(!v || v.dataType!=MLMultiArrayDataTypeFloat16 ||
            ![v.shape isEqualToArray:@[@1,@1,@(m),@(n)]]) return fail(@"type",err);
        [v getBytesWithHandler:^(const void *bytes,NSInteger size) {
            const uint16_t *src=(const uint16_t *)bytes;
            NSInteger rs=v.strides[2].integerValue, cs=v.strides[3].integerValue;
            if(cs==1 && rs==n) memcpy(out,src,2*n*m);
            else for(int r=0;r<m;r++) {
                if(cs==1) memcpy(out+r*n,src+r*rs,2*n);
                else for(int j=0;j<n;j++) out[r*n+j]=src[r*rs+j*cs];
            }
        }];
        times[2]=stamp();
        return 1;
    }
}
double clock_now(void){return stamp();}
