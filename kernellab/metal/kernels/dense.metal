// One simdgroup owns one row. K is specialized to the real checkpoint.
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.x >> 5;
float acc = 0.0f;
#pragma clang loop unroll(full)
for (uint base = 0; base < K; base += 32*V) {
    const uint ix = base + lane*V;
    if (ix >= K) break;
    for (uint j = 0; j < V; ++j) {
        acc += float(x[ix+j]) * float(w[row*K + ix+j]);
    }
}
const float total = simd_sum(acc);
if (lane == 0) out[row] = T(total);
