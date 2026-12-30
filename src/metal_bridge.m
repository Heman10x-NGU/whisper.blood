// Metal bridge, copied from llama.blood with the prefix renamed to wb_. See THIRD_PARTY.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "metal_bridge.h"

static const char wb_msl[] = {
#embed "kernels/common.metal"
    ,
#embed "kernels/matmul_enc.metal"
    ,
#embed "kernels/attn_enc.metal"
    ,
#embed "kernels/matmul_dec.metal"
    ,
#embed "kernels/attn_dec.metal"
    ,
#embed "kernels/audio.metal"
    ,
#embed "kernels/ops.metal"
    , 0};

static _Thread_local char wb_err[2048];
static int32_t wb_fail(const char *msg) { strlcpy(wb_err, msg ? msg : "unknown error", sizeof wb_err); return -1; }
static int32_t wb_fail_ns(NSError *e, const char *fb) { return wb_fail(e ? e.localizedDescription.UTF8String : fb); }
static uint64_t wb_keep(id o) { return (uint64_t)(uintptr_t)(__bridge_retained void *)o; }
#define WB_OBJ(T, h) ((__bridge T)(void *)(uintptr_t)(h))

uint64_t wb_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(wb_err);
    memcpy(buf, wb_err, n < len ? n : len);
    return n < len ? n : len;
}
int32_t wb_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    @autoreleasepool {
        // MTLCopyAllDevices returns the same GPU without the window server round trip (about 60 ms).
        id<MTLDevice> d = MTLCopyAllDevices().firstObject;
        if (!d) return wb_fail("no Metal device");
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (!q) return wb_fail("no command queue");
        *out_dev = wb_keep(d); *out_queue = wb_keep(q);
        return 0;
    }
}
uint64_t wb_device_info(uint64_t dev, uint32_t what) {
    id<MTLDevice> d = WB_OBJ(id<MTLDevice>, dev);
    switch (what) {
        case 0: return d.maxBufferLength;
        case 1: return d.recommendedMaxWorkingSetSize;
        case 2: return d.currentAllocatedSize;
        case 3: return [d supportsFamily:MTLGPUFamilyApple9];
        case 5: return (uint64_t)getpagesize();
        default: return 0;
    }
}
int32_t wb_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    @autoreleasepool {
        char p[4096];
        if (path_len >= sizeof p) return wb_fail("path too long");
        memcpy(p, path, path_len); p[path_len] = 0;
        int fd = open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return wb_fail(strerror(errno));
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return wb_fail("cannot stat model file"); }
        size_t page = (size_t)getpagesize();
        size_t map_len = ((size_t)st.st_size + page - 1) & ~(page - 1);
        void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) return wb_fail(strerror(errno));
        id<MTLBuffer> b = [WB_OBJ(id<MTLDevice>, dev) newBufferWithBytesNoCopy:m length:map_len
            options:MTLResourceStorageModeShared
            deallocator:^(void *ptr, NSUInteger len) { munmap(ptr, len); }];
        if (!b) { munmap(m, map_len); return wb_fail("newBufferWithBytesNoCopy failed"); }
        *out_buf = wb_keep(b); *out_file_len = (uint64_t)st.st_size;
        return 0;
    }
}
int32_t wb_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    @autoreleasepool {
        id<MTLBuffer> b = [WB_OBJ(id<MTLDevice>, dev) newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (!b) return wb_fail("newBufferWithLength failed");
        *out_buf = wb_keep(b);
        return 0;
    }
}
// The pools here matter: without one, `contents` leaves the buffer retained by the main thread until exit.
int32_t wb_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    @autoreleasepool {
        id<MTLBuffer> b = WB_OBJ(id<MTLBuffer>, buf);
        if (off > b.length || len > b.length - off) return wb_fail("buffer write out of range");
        memcpy((uint8_t *)b.contents + off, src, len);
        return 0;
    }
}
int32_t wb_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    @autoreleasepool {
        id<MTLBuffer> b = WB_OBJ(id<MTLBuffer>, buf);
        if (off > b.length || len > b.length - off) return wb_fail("buffer read out of range");
        memcpy(dst, (const uint8_t *)b.contents + off, len);
        return 0;
    }
}
int32_t wb_buffer_copy(uint64_t src, uint64_t src_off, uint64_t dst, uint64_t dst_off, uint64_t len) {
    @autoreleasepool {
        id<MTLBuffer> s = WB_OBJ(id<MTLBuffer>, src), d = WB_OBJ(id<MTLBuffer>, dst);
        if (src_off > s.length || len > s.length - src_off) return wb_fail("buffer copy: source range out of bounds");
        if (dst_off > d.length || len > d.length - dst_off) return wb_fail("buffer copy: target range out of bounds");
        uint8_t *to = (uint8_t *)d.contents + dst_off;
        const uint8_t *from = (const uint8_t *)s.contents + src_off;
        const size_t chunk = 2 << 20;
        if (len < 2 * chunk || s == d) { memmove(to, from, len); return 0; }
        dispatch_apply((len + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            const size_t a = i * chunk;
            memcpy(to + a, from + a, a + chunk > len ? len - a : chunk);
        });
        return 0;
    }
}
int32_t wb_library_new(uint64_t dev, uint64_t *out_lib) {
    @autoreleasepool {
        NSError *e = nil;
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> l = [WB_OBJ(id<MTLDevice>, dev) newLibraryWithSource:@(wb_msl) options:o error:&e];
        if (!l) return wb_fail_ns(e, "shader compile failed");
        *out_lib = wb_keep(l);
        return 0;
    }
}
int32_t wb_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *s = [[NSString alloc] initWithBytes:name length:name_len encoding:NSUTF8StringEncoding];
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        for (size_t i = 0; i < n_consts; i++) [v setConstantValue:&consts[i] type:MTLDataTypeUInt atIndex:i];
        id<MTLFunction> f = [WB_OBJ(id<MTLLibrary>, lib) newFunctionWithName:s constantValues:v error:&e];
        if (!f) return wb_fail_ns(e, "kernel not found");
        id<MTLComputePipelineState> p = [WB_OBJ(id<MTLDevice>, dev) newComputePipelineStateWithFunction:f error:&e];
        if (!p) return wb_fail_ns(e, "pipeline failed");
        *out_pipe = wb_keep(p);
        return 0;
    }
}
uint64_t wb_pipeline_info(uint64_t pipe, uint32_t what) {
    id<MTLComputePipelineState> p = WB_OBJ(id<MTLComputePipelineState>, pipe);
    return what == 0 ? p.maxTotalThreadsPerThreadgroup : what == 1 ? p.threadExecutionWidth : p.staticThreadgroupMemoryLength;
}
int32_t wb_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    @autoreleasepool {
        NSError *e = nil;
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        d.initialCapacity = n;
        id<MTLResidencySet> s = [WB_OBJ(id<MTLDevice>, dev) newResidencySetWithDescriptor:d error:&e];
        if (!s) return wb_fail_ns(e, "residency set failed");
        for (size_t i = 0; i < n; i++) [s addAllocation:WB_OBJ(id<MTLBuffer>, bufs[i])];
        [s commit];
        [s requestResidency];
        [WB_OBJ(id<MTLCommandQueue>, queue) addResidencySet:s];
        *out_set = wb_keep(s);
        return 0;
    }
}
int32_t wb_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [WB_OBJ(id<MTLCommandQueue>, queue) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!e) return wb_fail("no compute encoder");
        *out_cb = wb_keep(cb); *out_enc = wb_keep(e);
        return 0;
    }
}
int32_t wb_enc_pipeline(uint64_t enc, uint64_t pipe) {
    [WB_OBJ(id<MTLComputeCommandEncoder>, enc) setComputePipelineState:WB_OBJ(id<MTLComputePipelineState>, pipe)];
    return 0;
}
int32_t wb_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    id<MTLBuffer> b = WB_OBJ(id<MTLBuffer>, buf);
    if (!b || off >= b.length || index > 30) return wb_fail("bad buffer binding");
    [WB_OBJ(id<MTLComputeCommandEncoder>, enc) setBuffer:b offset:off atIndex:index];
    return 0;
}
int32_t wb_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    if (n == 0 || n > 1024 || index > 30) return wb_fail("bad params binding");
    [WB_OBJ(id<MTLComputeCommandEncoder>, enc) setBytes:src length:n * 4 atIndex:index];
    return 0;
}
int32_t wb_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    if (bytes % 16 != 0) return wb_fail("threadgroup memory must be a multiple of 16");
    [WB_OBJ(id<MTLComputeCommandEncoder>, enc) setThreadgroupMemoryLength:bytes atIndex:index];
    return 0;
}
int32_t wb_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    [WB_OBJ(id<MTLComputeCommandEncoder>, enc) dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                                              threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    return 0;
}
int32_t wb_enc_barrier(uint64_t enc) {
    [WB_OBJ(id<MTLComputeCommandEncoder>, enc) memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 0;
}
int32_t wb_cb_commit(uint64_t cb, uint64_t enc) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (__bridge_transfer id<MTLComputeCommandEncoder>)(void *)(uintptr_t)enc;
        [e endEncoding];
        [WB_OBJ(id<MTLCommandBuffer>, cb) commit];
        return 0;
    }
}
int32_t wb_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = (__bridge_transfer id<MTLCommandBuffer>)(void *)(uintptr_t)cb;
        [c waitUntilCompleted];
        *t0 = (uint64_t)(c.GPUStartTime * 1e9); *t1 = (uint64_t)(c.GPUEndTime * 1e9);
        if (c.status != MTLCommandBufferStatusCompleted) return wb_fail_ns(c.error, "command buffer failed");
        return 0;
    }
}
void wb_release(uint64_t h) { if (h) { id o = (__bridge_transfer id)(void *)(uintptr_t)h; (void)o; } }
