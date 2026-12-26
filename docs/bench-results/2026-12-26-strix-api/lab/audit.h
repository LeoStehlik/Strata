#pragma once
#include <cstdint>
namespace hcheck {
void init();
void report();
void compare(const float* x, const uint16_t* proj, const uint16_t* aux, const float* logit, const float* gate,
             const int32_t* ids, const float* weights, int rows, bool plan, const int32_t* res, const uint8_t* base,
             const unsigned long long* off, long long blob, const int32_t* layout, long long cap,
             const uint32_t* ctr, int grp, void* stream);
}
