// src/kernels/cuda/route_tail_skip.cu - see basalt/kernels/route_lossy.hpp.
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

// One block walks the window in strides of the block's size. The drop rule is window-wide ("every entry naming this
// expert is in its token's tail"), which shared copies of the window cannot carry past a blockful: one flag per expert
// can, so pass 1 clears a flag when any entry naming that expert is not in its token's tail, and pass 2 drops the
// entries whose expert's flag survived.
__global__ void __launch_bounds__(kRouteTailSkipThreads) route_tail_skip_kernel(int32_t* __restrict__ ids,
                                                                               float* __restrict__ w, ResidentTabs held,
                                                                               int n, int k, int R, int n_expert,
                                                                               unsigned long long* counts) {
    extern __shared__ uint8_t s_tail_all[];   // per expert: every entry naming it is in its token's tail
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) s_tail_all[e] = 1;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {   // pass 1: an entry out of its token's tail clears its expert
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) continue;
        if (route_weight_rank(w, i, k) < R) s_tail_all[e] = 0;
    }
    __syncthreads();
    unsigned long long mine = 0, misses = 0, drops = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {   // pass 2: the entries the rule drops
        const int32_t e = ids[i];
        const bool miss = e >= 0 && e < n_expert && !held.held(e);
        const bool drop = miss && s_tail_all[e] != 0 && route_weight_rank(w, i, k) >= R;
        if (drop) {
            ids[i] = -1;
            w[i] = 0.0f;
        }
        ++mine;
        misses += miss ? 1 : 0;
        drops += drop ? 1 : 0;
    }
    if (counts != nullptr) {
        if (mine != 0) atomicAdd(&counts[0], mine);
        if (misses != 0) atomicAdd(&counts[1], misses);
        if (drops != 0) atomicAdd(&counts[2], drops);
    }
}

}  // namespace

void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream) {
    if (rank < 1 || rank >= k || n_entries < 1 || n_entries > kRouteTailSkipMax || k < 1) return;
    const int threads = kRouteTailSkipThreads;
    const size_t shared = (size_t) (n_expert > 0 ? n_expert : 1);
    route_tail_skip_kernel<<<1, threads, shared, (cudaStream_t) stream>>>(ids, weights, held, n_entries, k, rank, n_expert,
                                                                         counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_tail_skip: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
