// KernelLab head | 151936 x 896 | 256 threads
constexpr uint K = 896u;
constexpr uint VECTORS = 2u;
constexpr uint ROWS = 151936u;
constexpr bool SPLIT = false;
// Body of an mx.fast.metal_kernel for a tile of BF16 vectors times an affine Q4 matrix.
// The grid assigns a SIMD group to four consecutive output channels. No tail rows
// are permitted. K is a multiple of 64. One lane consumes eight features at once.
const uint lane = thread_index_in_simdgroup;
const uint tile = thread_position_in_grid.x >> 5;
const device uint4 *words = reinterpret_cast<const device uint4*>(w);
const device uint4 *params = reinterpret_cast<const device uint4*>(affine);
const uint row = thread_position_in_grid.y * VECTORS;
float4 total[VECTORS];
#pragma clang loop unroll(full)
for (uint r=0; r<VECTORS; ++r) total[r] = float4(0.0f);

#pragma clang loop unroll(full)
for (uint base = 0; base < K/8; base += 32) {
    const uint col = base + lane;
    if (col >= K/8) break;

    const uint4 z = words[tile*(K/8) + col];
    const uint4 pair = params[tile*(K/64) + (col >> 3)];
    const float4 scales = as_type<float4>(pair & uint4(0xffff0000u));
    const float4 bias = as_type<float4>(pair << 16u);

    // Reading one weight tile for several requests trades registers for bandwidth.
    #pragma clang loop unroll(full)
    for (uint r=0; r<VECTORS; ++r) {
        const uint ix = (row+r)*K + col*8;
        const float a = float(x[ix]), b = float(x[ix+1]);
        const float c = float(x[ix+2]), d = float(x[ix+3]);
        const float e = float(x[ix+4]), f = float(x[ix+5]);
        const float g = float(x[ix+6]), h = float(x[ix+7]);
        const float sum = (a+b+c+d) + (e+f+g+h);

        // Scaling inputs by powers of two lets us use the weight bits in place.
        float4 dot;
        if (SPLIT) {
            const ushort4 lo = ushort4(z), hi = ushort4(z >> 16u);
            dot = (a*float4(lo & 15) + (b/16.0f)*float4(lo & 240)
                 + (c/256.0f)*float4(lo & 3840) + (d/4096.0f)*float4(lo & 61440))
                + (e*float4(hi & 15) + (f/16.0f)*float4(hi & 240)
                 + (g/256.0f)*float4(hi & 3840) + (h/4096.0f)*float4(hi & 61440));
        } else {
            dot = (a*float4(z & 15u) + (b/16.0f)*float4(z & 0xf0u)
                 + (c/256.0f)*float4(z & 0xf00u) + (d/4096.0f)*float4(z & 0xf000u))
                + ((e/65536.0f)*float4(z & 0xf0000u) + (f/1048576.0f)*float4(z & 0xf00000u)
                 + (g/16777216.0f)*float4(z & 0xf000000u) + (h/268435456.0f)*float4(z & 0xf0000000u));
        }
        total[r] += scales*dot + bias*sum;
    }
}
#pragma clang loop unroll(full)
for (uint r=0; r<VECTORS; ++r) {
    const float4 result = simd_sum(total[r]);
    if (lane == 0) {
        const uint start = (row+r)*ROWS + tile*4;
        out[start]   = T(result[0]);
        out[start+1] = T(result[1]);
        out[start+2] = T(result[2]);
        out[start+3] = T(result[3]);
    }
}
