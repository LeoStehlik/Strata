#include "strata/kernels/loop_adapter.hpp"
#include <hip/hip_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace k = strata::kernels;
static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
int main(int argc, char **argv) {
    if (argc != 3 || k::loop_adapter().loaded()) return 1;
    std::ofstream out(argv[2], std::ios::binary);
    for (int passes : {2,3}) {
        std::string desc, err;
        if (!k::loop_adapter_load(argv[1], passes, 0.0f, 48, 2560, 4, desc, err))
            throw std::runtime_error(err);
        auto &a = k::loop_adapter();
        std::printf("%s fingerprint=%016llx\n", desc.c_str(), (unsigned long long)a.weights_fingerprint);
        if (!a.loaded() || a.core_start!=16 || a.core_end!=32 || a.coda_lora_layers!=8 ||
            a.num_passes!=passes || a.total_lora_hooks<=0 || !a.weights_fingerprint) return 2;
        for (int rows : {1,16}) {
            size_t n = a.hc_dim * rows, bytes = n * sizeof(float);
            std::vector<float> h(n);
            float *x=nullptr,*prev=nullptr,*y=nullptr;
            check(hipMalloc((void**)&x,bytes)); check(hipMalloc((void**)&prev,bytes)); check(hipMalloc((void**)&y,bytes));
            for(size_t i=0;i<n;++i) h[i]=float(int(i%193)-96)*0.0125f;
            check(hipMemcpy(x,h.data(),bytes,hipMemcpyHostToDevice));
            for(size_t i=0;i<n;++i) h[i]=float(int(i%241)-120)*0.009f;
            check(hipMemcpy(prev,h.data(),bytes,hipMemcpyHostToDevice));
            for(int p=0;p<passes-1;++p) {
                for(int mixer : {0,1}) {
                    check(hipMemset(y,0xff,bytes));
                    if(mixer) k::loop_cross_pass_mixer(x,prev,y,p,0,rows,nullptr);
                    else k::loop_workspace_entry(x,prev,y,p,rows,nullptr);
                    check(hipGetLastError()); check(hipDeviceSynchronize());
                    check(hipMemcpy(h.data(),y,bytes,hipMemcpyDeviceToHost));
                    double norm=0;
                    for(float v:h) {if(!std::isfinite(v)) return 3; norm+=double(v)*v;}
                    if(norm<=0) return 4;
                    out.write(reinterpret_cast<const char*>(h.data()),bytes);
                }
            }
            check(hipFree(y));check(hipFree(prev));check(hipFree(x));
        }
        k::loop_adapter_free();
        if(k::loop_adapter().loaded()) return 5;
    }
    return out.good()?0:6;
}
