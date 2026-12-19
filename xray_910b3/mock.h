#pragma once
// Offline ABI-shaped declarations for syntax checks only, never a hardware backend.
enum aclDataType{ACL_FLOAT,ACL_FLOAT16,ACL_BF16,ACL_UINT8,ACL_INT32};
enum{ACL_MEM_MALLOC_HUGE_FIRST,ACL_FORMAT_ND,ACL_MEMCPY_DEVICE_TO_HOST,ACL_MEMCPY_HOST_TO_DEVICE,ACL_MEMCPY_DEVICE_TO_DEVICE,RTLD_NOW,RTLD_LOCAL};
struct aclTensor{};struct aclIntArray{};struct aclOpExecutor{};
using aclrtStream=void*;
void* dlopen(const char*,int){return nullptr;}void* dlsym(void*,const char*){return nullptr;}
int aclInit(const char*){return 0;}
int aclFinalize(){return 0;}
int aclrtSetDevice(int){return 0;}
int aclrtResetDevice(int){return 0;}
int aclrtCreateStream(aclrtStream*){return 0;}
int aclrtDestroyStream(aclrtStream){return 0;}
int aclrtSynchronizeStream(aclrtStream){return 0;}
int aclrtMalloc(void** p,size_t n,int){*p=malloc(n);return !*p;}
int aclrtFree(void* p){free(p);return 0;}
int aclrtMemcpy(void*,size_t,const void*,size_t,int){return 0;}
int aclrtMemcpyAsync(void*,size_t,const void*,size_t,int,aclrtStream){return 0;}
int aclrtMemset(void*,size_t,int32_t,size_t){return 0;}
aclTensor* aclCreateTensor(const int64_t*,size_t,aclDataType,const int64_t*,int64_t,int,const int64_t*,size_t,void*){static aclTensor t;return &t;}
aclIntArray* aclCreateIntArray(const int64_t*,size_t){static aclIntArray t;return &t;}
void aclDestroyIntArray(aclIntArray*){}void aclDestroyTensor(aclTensor*){}
int aclnnLayerNormV3GetWorkspaceSize(aclTensor*,aclTensor*,aclTensor*,int64_t,int64_t,double,aclTensor*,aclTensor*,aclTensor*,uint64_t*,aclOpExecutor**){return 1;}
int aclnnConfusionTransposeDGetWorkspaceSize(aclTensor*,aclIntArray*,aclIntArray*,bool,aclTensor*,uint64_t*,aclOpExecutor**){return 1;}
int aclnnMultilabelMarginLossGetWorkspaceSize(aclTensor*,aclTensor*,char*,aclTensor*,aclTensor*,uint64_t*,aclOpExecutor**){return 1;}
int aclnnLayerNormV3(void*,uint64_t,aclOpExecutor*,aclrtStream){return 1;}
int aclnnMultilabelMarginLoss(void*,uint64_t,aclOpExecutor*,aclrtStream){return 1;}
int aclnnConfusionTransposeD(void*,uint64_t,aclOpExecutor*,aclrtStream){return 1;}
