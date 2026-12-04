// src/kernels/cuda/mk12_pdl_stubs.cu
// 1. Native Blackwell (sm_120 / CUDA 13.0) Programmatic Dependent Launch (PDL) runtime.
// 2. Clean compile-out stubs for removed AMD RDNA and Inkling 2 hooks.
#include "strata/kernels/pdl.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::kernels {

bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen) {
            if (e.first.first == kernel && e.first.second == dev) {
                found = true;
                ok = e.second;
                break;
            }
        }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    static const int mode = [] {
        const char* v = std::getenv("STRATA_DF_PDL");
        return v ? std::atoi(v) : 1;
    }();
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0)) {
            return false;
        }
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
}

// AMD RDNA paths are stripped in PStrata MK (NVIDIA Blackwell sm_120 exclusive).
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }

}  // namespace strata::kernels

namespace strata::poly {

// Inkling 2 SiTU activation is stripped in PStrata MK (Qwen4-35B-A3B uses SwiGLU exclusively).
void situ_rows(const float*, float*, int, int, float, float, void*, void*, const ExpertScales*) {
    throw std::runtime_error("situ_rows is not used by Qwen4-35B-A3B in PStrata MK");
}

}  // namespace strata::poly
