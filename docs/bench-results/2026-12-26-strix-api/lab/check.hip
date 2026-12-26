#include "audit.h"
#include <hip/hip_runtime.h>
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace hcheck {
using namespace strata::kernels;
#define HIP(x) do { auto r=(x); if(r!=hipSuccess) {fprintf(stderr,"audit %d %s\n",__LINE__,hipGetErrorString(r));std::abort();}} while (0)
struct Scratch {
    float logits[8*256], gate[8], w[8*8];
    int32_t ids[8*8], layout[4096];
    uint32_t err;
};
struct Data { Scratch work[2]; unsigned long long totals[9][13]; };
static Data* data = nullptr;
void init() {
    if (data) return;
    HIP(hipMalloc(&data,sizeof(Data)));
    HIP(hipMemset(data,0,sizeof(Data)));
}
void report() {
    if (!data) return;
    HIP(hipDeviceSynchronize());
    unsigned long long tmp[9][13];
    HIP(hipMemcpy(tmp,data->totals,sizeof tmp,hipMemcpyDeviceToHost));
    for (int i=1;i<=8;++i) {
        if (!tmp[i][0]) continue;
        std::fprintf(stderr,"halo-router-audit %d",i);
        for (auto v:tmp[i]) std::fprintf(stderr," %llu",v);
        std::fprintf(stderr,"\n");
    }
}
__global__ void compare_rows(const Scratch* s,const float* logit,const float* gate,const int32_t* ids,const float* weights,int rows,
                             const int32_t* plan, long long cap, const uint32_t* ctr, unsigned long long* t) {
    const int j=threadIdx.x;
    if(j==0) {
        atomicAdd(t,1ULL);
        if(plan) atomicAdd(t+1,1ULL);
        if(gate) atomicAdd(t+2,1ULL);
        if(*ctr!=0) atomicAdd(t+3,1ULL);
    }
    for(int k=j;k<256*rows;k+=256) if(__float_as_uint(logit[k])!=__float_as_uint(s->logits[k])) atomicAdd(t+4,1ULL);
    if(gate && j<rows && __float_as_uint(gate[j])!=__float_as_uint(s->gate[j])) atomicAdd(t+5,1ULL);
    if(j<rows*8 && ids[j]!=s->ids[j]) atomicAdd(t+6,1ULL);
    if(j<rows*8 && __float_as_uint(weights[j])!=__float_as_uint(s->w[j])) atomicAdd(t+7,1ULL);
    if(!plan) return;
    if(j==0 && (s->err || plan[0]!=s->layout[0] || plan[1]!=s->layout[1] || plan[2]!=s->layout[2] ||
                plan[0]<1 || plan[0]>rows*8 || plan[1]!=rows*8)) atomicAdd(t+8,1ULL);
    const int fs=4, dst=fs+cap+1, tok=dst+cap, ptr=(tok+cap+1)&~1;
    if(j<=s->layout[0] && j<=rows*8 && plan[fs+j]!=s->layout[fs+j]) atomicAdd(t+9,1ULL);
    if(j<rows*8 && (plan[dst+j]!=s->layout[dst+j] || plan[tok+j]!=s->layout[tok+j])) atomicAdd(t+10,1ULL);
    if(j<s->layout[0] && j<rows*8) {
        const int lo=s->layout[fs+j], hi=s->layout[fs+j+1];
        bool broken=lo<0 || hi>8*rows || hi<=lo;
        unsigned long long m1=0,m2=0;
        if(!broken) for(int k=lo; k<hi; ++k) {
            const int a=plan[dst+k], b=s->layout[dst+k];
            if (a<0||b<0||a>=rows*8||b>=rows*8||plan[tok+k]!=(a>>3)||s->layout[tok+k]!=(b>>3)) { broken=true;break; }
            m1|=1ULL<<a; m2|=1ULL<<b;
        }
        if(broken || m1!=m2 || __popcll(m1)!=hi-lo) atomicAdd(t+12,1ULL);
    }
    if(j<2*s->layout[0] && j<2*rows*8 && plan[ptr+j]!=s->layout[ptr+j]) atomicAdd(t+11,1ULL);
}
void compare(const float* x, const uint16_t* proj, const uint16_t* aux, const float* logit, const float* gate,
             const int32_t* ids, const float* weights, int rows, bool plan, const int32_t* res, const uint8_t* base,
             const unsigned long long* off, long long blob, const int32_t* layout, long long cap,
             const uint32_t* ctr, int grp, void* stream) {
    if (!data || grp<0 || grp>1 || rows<1 || rows>8 || cap>400 || !plan) std::abort();
    Scratch* s=&data->work[grp];
    bool got=aux && bf16_gemv_fp32_mmvf_multi_aux(x,2048,proj,s->logits,256,2048,256,rows,aux,s->gate,1,stream);
    if (!got) bf16_gemv_fp32_mmvf_multi(x,2048,proj,s->logits,256,2048,256,rows,stream);
    route_and_plan_256x8(s->logits,s->ids,s->w,rows,res,base,off,blob,s->layout,cap,stream,&s->err);
    compare_rows<<<1,256,0,(hipStream_t)stream>>>(s,logit,got?gate:nullptr,ids,weights,rows,plan?layout:nullptr,cap,ctr,data->totals[rows]);
    HIP(hipGetLastError());
}
} // namespace hcheck
