// KernelLab choose | 1 x 151936 | 512 threads
constexpr uint K = 151936u;
constexpr uint V = 4u;
constexpr uint WG = 512u;
// Reduce normalized scores in a single workgroup per request. Resolve ties
// by taking the lowest vocabulary index, including across simdgroups.
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = tid >> 5;
const uint row = threadgroup_position_in_grid.y;
threadgroup float scores[32];
threadgroup uint ids[32];
float best = -INFINITY;
uint index = 0xffffffffu;
#pragma clang loop unroll(disable)
for (uint start = tid*V; start < K; start += WG*V) {
    for (uint j = 0; j < V; ++j) {
        const uint i = start + j;
        float value = float(x[row*K+i]);
        if (value > best) { best = value; index = i; }
    }
}
float high = simd_max(best);
uint first = simd_min(best == high ? index : 0xffffffffu);
if (lane == 0) { scores[sg] = high; ids[sg] = first; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    best = lane < WG/32 ? scores[lane] : -INFINITY;
    index = lane < WG/32 ? ids[lane] : 0xffffffffu;
    high = simd_max(best);
    first = simd_min(best == high ? index : 0xffffffffu);
    if (lane == 0) out[row] = first == 0xffffffffu ? 0u : first;
}
