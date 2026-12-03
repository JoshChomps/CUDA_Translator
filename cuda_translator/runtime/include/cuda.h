/**
 * CUDA Driver API Compatibility Header
 * Used by CUDA_Translator interception runtime.
 */

#ifndef CUDA_TRANSLATOR_CUDA_H
#define CUDA_TRANSLATOR_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cudaError_enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_DEINITIALIZED = 4,
    CUDA_ERROR_NO_DEVICE = 100,
    CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_IMAGE = 200,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_FOUND = 500,
    CUDA_ERROR_NOT_READY = 600,
    CUDA_ERROR_ILLEGAL_ADDRESS = 700,
    CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = 900,
    CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = 901
} CUresult;

typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef struct CUgraph_st* CUgraph;
typedef struct CUgraphExec_st* CUgraphExec;
typedef struct CUgraphNode_st* CUgraphNode;
typedef unsigned long long CUmemGenericAllocationHandle;
typedef void (*CUhostFn)(void *userData);
typedef uintptr_t CUdeviceptr;

typedef enum CUmemAccess_flags_enum {
    CU_MEM_ACCESS_FLAGS_PROT_NONE = 0,
    CU_MEM_ACCESS_FLAGS_PROT_READ = 1,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
} CUmemAccess_flags;

typedef struct CUmemLocation_st {
    int type;
    int id;
} CUmemLocation;

typedef struct CUmemAccessDesc_st {
    CUmemLocation location;
    CUmemAccess_flags flags;
} CUmemAccessDesc;

// Device Attributes
typedef enum CUdevice_attribute_enum {
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
} CUdevice_attribute;

#ifndef CUDAAPI
#ifdef _WIN32
#define CUDAAPI __declspec(dllexport)
#else
#define CUDAAPI __attribute__((visibility("default")))
#endif
#endif

// Driver Initialization and Device Query
CUDAAPI CUresult cuInit(unsigned int Flags);
CUDAAPI CUresult cuDriverGetVersion(int *driverVersion);
CUDAAPI CUresult cuDeviceGetCount(int *count);
CUDAAPI CUresult cuDeviceGet(CUdevice *device, int ordinal);
CUDAAPI CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
CUDAAPI CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev);
CUDAAPI CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev);
CUDAAPI CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev);
CUDAAPI CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev);
CUDAAPI CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
CUDAAPI CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev);
CUDAAPI CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active);

// Context Management
CUDAAPI CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev);
CUDAAPI CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
CUDAAPI CUresult cuCtxDestroy(CUcontext ctx);
CUDAAPI CUresult cuCtxDestroy_v2(CUcontext ctx);
CUDAAPI CUresult cuCtxPushCurrent(CUcontext ctx);
CUDAAPI CUresult cuCtxPushCurrent_v2(CUcontext ctx);
CUDAAPI CUresult cuCtxPopCurrent(CUcontext *pctx);
CUDAAPI CUresult cuCtxPopCurrent_v2(CUcontext *pctx);
CUDAAPI CUresult cuCtxSetCurrent(CUcontext ctx);
CUDAAPI CUresult cuCtxGetCurrent(CUcontext *pctx);
CUDAAPI CUresult cuCtxGetStreamPriorityRange(int *leastPriority, int *greatestPriority);
CUDAAPI CUresult cuCtxSynchronize(void);

// Memory Management
CUDAAPI CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize);
CUDAAPI CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
CUDAAPI CUresult cuMemAllocHost(void **pp, size_t bytesize);
CUDAAPI CUresult cuMemAllocHost_v2(void **pp, size_t bytesize);
CUDAAPI CUresult cuMemFreeHost(void *p);
CUDAAPI CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags);
CUDAAPI CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream);
CUDAAPI CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream);
CUDAAPI CUresult cuMemFree(CUdeviceptr dptr);
CUDAAPI CUresult cuMemFree_v2(CUdeviceptr dptr);
CUDAAPI CUresult cuMemGetInfo(size_t *free, size_t *total);
CUDAAPI CUresult cuMemGetInfo_v2(size_t *free, size_t *total);
CUDAAPI CUresult cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr);
CUDAAPI CUresult cuMemGetAddressRange_v2(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr);
CUDAAPI CUresult cuPointerGetAttribute(void *data, int attribute, CUdeviceptr ptr);
CUDAAPI CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
CUDAAPI CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
CUDAAPI CUresult cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream);
CUDAAPI CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream);
CUDAAPI CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUDAAPI CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUDAAPI CUresult cuMemcpyDtoHAsync(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
CUDAAPI CUresult cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
CUDAAPI CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount);
CUDAAPI CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount);
CUDAAPI CUresult cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
CUDAAPI CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
CUDAAPI CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N);
CUDAAPI CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N);
CUDAAPI CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream);
CUDAAPI CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N);
CUDAAPI CUresult cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us, size_t N);
CUDAAPI CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N);
CUDAAPI CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N);

// Virtual Memory Management (VMM)
CUDAAPI CUresult cuMemGetAllocationGranularity(size_t *granularity, const void *prop, int option);
CUDAAPI CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags);
CUDAAPI CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size);
CUDAAPI CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size, const void *prop, unsigned long long flags);
CUDAAPI CUresult cuMemRelease(CUmemGenericAllocationHandle handle);
CUDAAPI CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags);
CUDAAPI CUresult cuMemUnmap(CUdeviceptr ptr, size_t size);
CUDAAPI CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count);
CUDAAPI CUresult cuMemGetAccess(unsigned long long *flags, const CUmemLocation *location, CUdeviceptr ptr);

// Stream, Event, Callback, & Graph Management
CUDAAPI CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags);
CUDAAPI CUresult cuStreamSynchronize(CUstream hStream);
CUDAAPI CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags);
CUDAAPI CUresult cuStreamDestroy(CUstream hStream);
CUDAAPI CUresult cuStreamDestroy_v2(CUstream hStream);
CUDAAPI CUresult cuStreamWriteValue32(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags);
CUDAAPI CUresult cuStreamWriteValue32_v2(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags);
CUDAAPI CUresult cuStreamWaitValue32(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags);
CUDAAPI CUresult cuStreamWaitValue32_v2(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags);
CUDAAPI CUresult cuLaunchHostFunc(CUstream hStream, CUhostFn fn, void *userData);
CUDAAPI CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags);
CUDAAPI CUresult cuEventRecord(CUevent hEvent, CUstream hStream);
CUDAAPI CUresult cuEventSynchronize(CUevent hEvent);
CUDAAPI CUresult cuEventQuery(CUevent hEvent);
CUDAAPI CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd);
CUDAAPI CUresult cuEventDestroy(CUevent hEvent);
CUDAAPI CUresult cuEventDestroy_v2(CUevent hEvent);
CUDAAPI CUresult cuStreamBeginCapture(CUstream hStream, int mode);
CUDAAPI CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode);
CUDAAPI CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph);
CUDAAPI CUresult cuStreamIsCapturing(CUstream hStream, int *captureStatus);
CUDAAPI CUresult cuGraphCreate(CUgraph *phGraph, unsigned int flags);
CUDAAPI CUresult cuGraphDestroy(CUgraph hGraph);
CUDAAPI CUresult cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags);
CUDAAPI CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags);
CUDAAPI CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream);
CUDAAPI CUresult cuGraphExecDestroy(CUgraphExec hGraphExec);

// Module, Occupancy, & Kernel Launch
CUDAAPI CUresult cuModuleLoadData(CUmodule *module, const void *image);
CUDAAPI CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, void **options, void **optionValues);
CUDAAPI CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
CUDAAPI CUresult cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name);
CUDAAPI CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name);
CUDAAPI CUresult cuModuleUnload(CUmodule hmod);
CUDAAPI CUresult cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc);
CUDAAPI CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize);
CUDAAPI CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra);

// Symbol Resolution Interposition
CUDAAPI CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);
CUDAAPI CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, void *symbolStatus);

#ifdef __cplusplus
}
#endif

#endif // CUDA_TRANSLATOR_CUDA_H
