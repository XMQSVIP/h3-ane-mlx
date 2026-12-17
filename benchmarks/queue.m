// Standalone measurement. The buffers here belong to Metal, never alias MLX
// allocations. Keep the same queue and cached pipelines across all samples.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
static id<MTLBuffer> buffers[5];

int compile_kernels(const char *source) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        pipelines = [NSMutableDictionary new];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        library = [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
                                    options:options error:&error];
        if (!library) NSLog(@"%@", error.localizedDescription);
        return library != nil && queue != nil;
    }
}

void *allocate(int index, size_t n) {
    if (index < 0 || index >= 5 || !n) return NULL;
    @autoreleasepool {
        buffers[index] = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        return buffers[index].contents;
    }
}

// mode 0: one complete dot product. Modes 1 and 2 dispatch disjoint column
// stripes, with a CPU wait per stripe or only on the last command buffer.
int run_q6(int bm, int bn, int m, int k, int n, int mode, double *timing) {
    if (m <= 0 || k <= 0 || k%64 || n <= 0 || n%128 || mode < 0 || mode > 2) return 0;
    size_t nk = (size_t)n*k;
    size_t sizes[] = {nk/4*3, nk/32, nk/32, (size_t)m*k*2, (size_t)m*n*2};
    for (int i=0; i<5; ++i) if (buffers[i].length != sizes[i]) return 0;
    @autoreleasepool {
        NSString *name = [NSString stringWithFormat:@"q6_%d_%d",bm,bn];
        id<MTLComputePipelineState> pso = pipelines[name];
        if (!pso) {
            NSError *err = nil;
            id<MTLFunction> fn = [library newFunctionWithName:name];
            if (!fn) return 0;
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { NSLog(@"%@",err); return 0; }
            pipelines[name] = pso;
        }
        if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128) return 0;
        int parts = mode ? 4 : 1;
        if ((n/bn)%parts) return 0;
        id<MTLCommandBuffer> cmds[4];
        for (int i=0; i<parts; ++i) {
            int col = i*(n/bn/parts);
            cmds[i] = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmds[i] computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (int j=0; j<5; ++j) [enc setBuffer:buffers[j] offset:0 atIndex:j];
            int params[] = {k,n,m,col};
            [enc setBytes:params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n/bn/parts,(m+bm-1)/bm,1)
                threadsPerThreadgroup:MTLSizeMake(32,2,2)];
            [enc endEncoding];
            [cmds[i] commit];
            if (mode == 1) [cmds[i] waitUntilCompleted];
        }
        [cmds[parts-1] waitUntilCompleted];
        for (int i=0; i<parts; ++i) {
            if (cmds[i].status != MTLCommandBufferStatusCompleted) {
                NSLog(@"%@", cmds[i].error);
                return 0;
            }
        }
        timing[0] = cmds[0].GPUStartTime;
        timing[1] = cmds[parts-1].GPUEndTime;
        return 1;
    }
}
