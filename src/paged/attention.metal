#include <metal_stdlib>
using namespace metal;

// FP32 SmolLM2-135M: nine query heads share three KV heads, width 64.
// Each packed row has an absolute position, block-table base, and write slot.
struct Row { uint pos; uint base; uint slot; };

inline float angle(uint pos, uint d) {
    return float(pos) * pow(100000.0f, -float(d % 32) / 32.0f);
}

kernel void scatter_kv(
    device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
    device float *keys [[buffer(2)]], device float *values [[buffer(3)]],
    device const Row *rows [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 192, d = i % 64;
    uint dst = rows[row].slot * 192 + i % 192;
    float a = angle(rows[row].pos, d);
    float paired = d < 32 ? -k[i+32] : k[i-32];
    keys[dst] = k[i] * cos(a) + paired * sin(a);
    values[dst] = v[i];
}

kernel void paged_attention(
    device const float *q [[buffer(0)]], device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]], device const Row *rows [[buffer(3)]],
    device const uint *tables [[buffer(4)]], constant uint &page_size [[buffer(5)]],
    device float *out [[buffer(6)]], uint index [[thread_position_in_grid]]) {
    uint row = index / 9, head = index % 9;
    float query[64], acc[64];
    for (uint d=0; d<64; ++d) {
        float a = angle(rows[row].pos, d);
        uint i = index*64+d;
        float paired = d < 32 ? -q[i+32] : q[i-32];
        query[d] = q[i] * cos(a) + paired * sin(a);
        acc[d] = 0;
    }
    // Online softmax keeps one accumulator per query head, independent of history length.
    float max_score = -INFINITY, sum = 0;
    for (uint pos=0; pos<=rows[row].pos; ++pos) {
        uint block = tables[rows[row].base + pos/page_size];
        uint kv = ((block*page_size + pos%page_size)*3 + head/3)*64;
        float score = 0;
        for (uint d=0; d<64; ++d) score += query[d]*keys[kv+d];
        score *= 0.125f;
        float next_max = max(max_score, score);
        float old_scale = exp(max_score - next_max), weight = exp(score - next_max);
        sum = sum*old_scale + weight;
        for (uint d=0; d<64; ++d) acc[d] = acc[d]*old_scale + weight*values[kv+d];
        max_score = next_max;
    }
    for (uint d=0; d<64; ++d) out[index*64+d] = acc[d]/sum;
}
