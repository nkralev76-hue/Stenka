// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// NNUE inference for Stenka (768 -> 256 ClampedReLU -> 1).
#include "nnue.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace NNUE {

namespace {

// File format (little endian, 394760 bytes including the 4-byte magic):
//   int16 w1[768][256] | int16 b1[256] | int16 w2[512] | int32 b2
// Magic: "SMR\1" residual +-50, "SMR\2" residual +-400, "SMA\1" absolute
//        (all int32 accumulator, QA=255);
//        "SMr\1" residual +-400, "SMa\1" absolute (int16 accumulator, QA=181).
// Feature layout: 768 = (colour * 6 + pieceType) * 64 + square, per perspective,
// where perspective 1 mirrors colours and flips the square vertically.
struct Weights {
    int16_t w1[FEAT][HIDDEN];
    int16_t b1[HIDDEN];
    int16_t w2[2 * HIDDEN];
    int32_t b2;
};

Weights W;
bool loaded_ = false;
bool useNnue_ = false; // pilot default: HCE stays the default (keeps the Qe5 gate green)
bool tracking_ = false;
bool absolute_ = false;
bool small16_ = false;
bool fast16_ = false;  // int16 accumulator proven in range and int32 output sum provably safe
int clamp_ = RESIDUAL_CLAMP;
std::string source_ = "embedded";

#include "nnue_net.inc"

constexpr size_t kHeaderBytes = 4;
constexpr size_t kW1Bytes = size_t(FEAT) * HIDDEN * sizeof(int16_t);
constexpr size_t kB1Bytes = HIDDEN * sizeof(int16_t);
constexpr size_t kW2Bytes = 2 * HIDDEN * sizeof(int16_t);
constexpr size_t kFileBytes = kHeaderBytes + kW1Bytes + kB1Bytes + kW2Bytes + sizeof(int32_t);

bool parse_net(const unsigned char* data, size_t n) {
    if (n != kFileBytes) return false;
    if (data[0] != 'S' || data[1] != 'M') return false;
    const char kind = char(data[2]);
    const unsigned char ver = data[3];
    bool abs = false, small = false;
    int clamp = RESIDUAL_CLAMP;
    if (kind == 'R' && ver == 1) { clamp = 50; }
    else if (kind == 'R' && ver == 2) { clamp = 400; }
    else if (kind == 'A' && ver == 1) { abs = true; clamp = 0; }
    else if (kind == 'r' && ver == 1) { small = true; clamp = 400; }
    else if (kind == 'a' && ver == 1) { small = true; abs = true; clamp = 0; }
    else return false;
    const unsigned char* p = data + kHeaderBytes;
    std::memcpy(W.w1, p, kW1Bytes); p += kW1Bytes;
    std::memcpy(W.b1, p, kB1Bytes); p += kB1Bytes;
    std::memcpy(W.w2, p, kW2Bytes); p += kW2Bytes;
    std::memcpy(&W.b2, p, sizeof(int32_t));
    absolute_ = abs;
    small16_ = small;
    clamp_ = clamp;
    // Safety certificates for the fast int16 path:
    //  1) |acc[h]| <= 32 * max|w1| + max|b1| <= ACC16_MAX  (upper clamp is a no-op)
    //  2) 4 chunks * 2 * ACC16_MAX * max|w2| <= INT32_MAX (int32 madd accumulation per 64-neuron group cannot overflow)
    int maxW1 = 0, maxB1 = 0, maxW2 = 0;
    for (int f = 0; f < FEAT; f++)
        for (int h = 0; h < HIDDEN; h++)
            maxW1 = std::max(maxW1, std::abs(int(W.w1[f][h])));
    for (int h = 0; h < HIDDEN; h++)
        maxB1 = std::max(maxB1, std::abs(int(W.b1[h])));
    for (int i = 0; i < 2 * HIDDEN; i++)
        maxW2 = std::max(maxW2, std::abs(int(W.w2[i])));
    fast16_ = small
        && (int64_t(32) * maxW1 + maxB1 <= ACC16_MAX)
        && (int64_t(4) * 2 * ACC16_MAX * maxW2 <= INT32_MAX);
    loaded_ = true;
    tracking_ = useNnue_; // no make/unmake overhead while NNUE is disabled
    return true;
}

inline int pc_index(Piece p) {
    return (int(p) >> 3) * 6 + (int(p) & 7) - 1;
}

inline int feat_index(int pc, int sq, int persp) {
    int c = pc / 6, t = pc % 6;
    if (persp) { c ^= 1; sq ^= 56; }
    return (c * 6 + t) * 64 + sq;
}

// ---- int32 accumulator (QA=255) ----
inline void add_piece32(Accumulator& a, int pc, int sq) {
    const int16_t* r0 = W.w1[feat_index(pc, sq, 0)];
    const int16_t* r1 = W.w1[feat_index(pc, sq, 1)];
    int32_t* v0 = a.v[0];
    int32_t* v1 = a.v[1];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 8) {
        __m256i w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i)));
        __m256i w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i)));
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v0 + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v0 + i), _mm256_add_epi32(a0, w0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v1 + i), _mm256_add_epi32(a1, w1));
    }
#else
    for (int i = 0; i < HIDDEN; i++) {
        v0[i] += r0[i];
        v1[i] += r1[i];
    }
#endif
}

inline void sub_piece32(Accumulator& a, int pc, int sq) {
    const int16_t* r0 = W.w1[feat_index(pc, sq, 0)];
    const int16_t* r1 = W.w1[feat_index(pc, sq, 1)];
    int32_t* v0 = a.v[0];
    int32_t* v1 = a.v[1];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 8) {
        __m256i w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i)));
        __m256i w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i)));
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v0 + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v0 + i), _mm256_sub_epi32(a0, w0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v1 + i), _mm256_sub_epi32(a1, w1));
    }
#else
    for (int i = 0; i < HIDDEN; i++) {
        v0[i] -= r0[i];
        v1[i] -= r1[i];
    }
#endif
}

// Fused int32 delta: applies up to 4 terms in one pass.
void apply_terms32(Accumulator& a, const DeltaTerm* t, int n) {
    const int16_t* r[4][2];
    int sign[4];
    for (int k = 0; k < n; k++) {
        const int pc = pc_index(t[k].p);
        const int sq = int(t[k].sq);
        r[k][0] = W.w1[feat_index(pc, sq, 0)];
        r[k][1] = W.w1[feat_index(pc, sq, 1)];
        sign[k] = t[k].sign;
    }
    int32_t* v0 = a.v[0];
    int32_t* v1 = a.v[1];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 8) {
        __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v0 + i));
        __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1 + i));
        for (int k = 0; k < n; k++) {
            __m256i w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r[k][0] + i)));
            __m256i w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r[k][1] + i)));
            if (sign[k] > 0) {
                x0 = _mm256_add_epi32(x0, w0);
                x1 = _mm256_add_epi32(x1, w1);
            } else {
                x0 = _mm256_sub_epi32(x0, w0);
                x1 = _mm256_sub_epi32(x1, w1);
            }
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(v0 + i), x0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(v1 + i), x1);
    }
#else
    for (int i = 0; i < HIDDEN; i++) {
        int32_t x0 = v0[i], x1 = v1[i];
        for (int k = 0; k < n; k++) {
            x0 += sign[k] * int32_t(r[k][0][i]);
            x1 += sign[k] * int32_t(r[k][1][i]);
        }
        v0[i] = x0;
        v1[i] = x1;
    }
#endif
}

// ---- int16 accumulator (QA=181) ----
inline void add_piece16(Accumulator& a, int pc, int sq) {
    const int16_t* r0 = W.w1[feat_index(pc, sq, 0)];
    const int16_t* r1 = W.w1[feat_index(pc, sq, 1)];
    int16_t* s0 = a.s[0];
    int16_t* s1 = a.s[1];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 16) {
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i));
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i));
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(s0 + i), _mm256_add_epi16(a0, w0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(s1 + i), _mm256_add_epi16(a1, w1));
    }
#else
    for (int i = 0; i < HIDDEN; i++) {
        s0[i] = int16_t(s0[i] + r0[i]);
        s1[i] = int16_t(s1[i] + r1[i]);
    }
#endif
}

inline void sub_piece16(Accumulator& a, int pc, int sq) {
    const int16_t* r0 = W.w1[feat_index(pc, sq, 0)];
    const int16_t* r1 = W.w1[feat_index(pc, sq, 1)];
    int16_t* s0 = a.s[0];
    int16_t* s1 = a.s[1];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 16) {
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i));
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i));
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(s0 + i), _mm256_sub_epi16(a0, w0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(s1 + i), _mm256_sub_epi16(a1, w1));
    }
#else
    for (int i = 0; i < HIDDEN; i++) {
        s0[i] = int16_t(s0[i] - r0[i]);
        s1[i] = int16_t(s1[i] - r1[i]);
    }
#endif
}

// Fused int16 delta: applies up to 4 terms in one pass over the accumulator.
void apply_terms16(Accumulator& a, const DeltaTerm* t, int n) {
    const int16_t* r[4][2];
    int sign[4];
    for (int k = 0; k < n; k++) {
        const int pc = pc_index(t[k].p);
        const int sq = int(t[k].sq);
        r[k][0] = W.w1[feat_index(pc, sq, 0)];
        r[k][1] = W.w1[feat_index(pc, sq, 1)];
        sign[k] = t[k].sign;
    }
    int16_t* s0 = a.s[0];
    int16_t* s1 = a.s[1];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 16) {
        __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i));
        __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i));
        for (int k = 0; k < n; k++) {
            __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[k][0] + i));
            __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[k][1] + i));
            if (sign[k] > 0) {
                x0 = _mm256_add_epi16(x0, w0);
                x1 = _mm256_add_epi16(x1, w1);
            } else {
                x0 = _mm256_sub_epi16(x0, w0);
                x1 = _mm256_sub_epi16(x1, w1);
            }
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(s0 + i), x0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(s1 + i), x1);
    }
#else
    for (int i = 0; i < HIDDEN; i++) {
        int v0 = s0[i], v1 = s1[i];
        for (int k = 0; k < n; k++) {
            v0 += sign[k] * int(r[k][0][i]);
            v1 += sign[k] * int(r[k][1][i]);
        }
        s0[i] = int16_t(v0);
        s1[i] = int16_t(v1);
    }
#endif
}

int output32(const Accumulator& acc, int stm) {
    const int32_t* us = acc.v[stm & 1];
    const int32_t* them = acc.v[(stm & 1) ^ 1];
    int64_t raw = W.b2;
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmax = _mm256_set1_epi32(ACC_MAX);
    __m256i s0 = _mm256_setzero_si256();
    __m256i s1 = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN; i += 8) {
        __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(us + i));
        x = _mm256_min_epi32(_mm256_max_epi32(x, zero), vmax);
        __m256i w = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(W.w2 + i)));
        s0 = _mm256_add_epi64(s0, _mm256_mul_epi32(x, w));
        s1 = _mm256_add_epi64(s1, _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(w, 32)));
    }
    for (int i = 0; i < HIDDEN; i += 8) {
        __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(them + i));
        x = _mm256_min_epi32(_mm256_max_epi32(x, zero), vmax);
        __m256i w = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(W.w2 + HIDDEN + i)));
        s0 = _mm256_add_epi64(s0, _mm256_mul_epi32(x, w));
        s1 = _mm256_add_epi64(s1, _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(w, 32)));
    }
    s0 = _mm256_add_epi64(s0, s1);
    alignas(32) int64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), s0);
    raw += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
    for (int i = 0; i < HIDDEN; i++) {
        int32_t x = us[i];
        x = x < 0 ? 0 : (x > ACC_MAX ? ACC_MAX : x);
        raw += (int64_t)x * W.w2[i];
    }
    for (int i = 0; i < HIDDEN; i++) {
        int32_t x = them[i];
        x = x < 0 ? 0 : (x > ACC_MAX ? ACC_MAX : x);
        raw += (int64_t)x * W.w2[HIDDEN + i];
    }
#endif
    constexpr int64_t DIV = int64_t(QA) * QA;
    int64_t adj = raw >= 0 ? raw + DIV / 2 : raw - DIV / 2;
    return (int)(adj / DIV);
}

// Fast int16 output: activation upper clamp is skipped (provably a no-op) and
// madd results are accumulated in int32 lanes within 128-neuron groups
// (provably overflow-free for max|w2| <= 4096), widened to int64 per group.
int output16_fast(const Accumulator& acc, int stm) {
    const int16_t* us = acc.s[stm & 1];
    const int16_t* them = acc.s[(stm & 1) ^ 1];
    int64_t raw = W.b2;
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    __m256i lo = _mm256_setzero_si256();
    __m256i hi = _mm256_setzero_si256();
    for (int g = 0; g < HIDDEN; g += 64) {
        __m256i su = _mm256_setzero_si256();
        __m256i sh = _mm256_setzero_si256();
        for (int i = g; i < g + 64; i += 16) {
            __m256i x = _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i)), zero);
            __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.w2 + i));
            su = _mm256_add_epi32(su, _mm256_madd_epi16(x, w));
            __m256i y = _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i)), zero);
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.w2 + HIDDEN + i));
            sh = _mm256_add_epi32(sh, _mm256_madd_epi16(y, v));
        }
        lo = _mm256_add_epi64(lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(su)));
        hi = _mm256_add_epi64(hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(su, 1)));
        lo = _mm256_add_epi64(lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sh)));
        hi = _mm256_add_epi64(hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sh, 1)));
    }
    lo = _mm256_add_epi64(lo, hi);
    alignas(32) int64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), lo);
    raw += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
    for (int i = 0; i < HIDDEN; i++) {
        int32_t x = us[i];
        if (x < 0) x = 0;
        raw += (int64_t)x * W.w2[i];
    }
    for (int i = 0; i < HIDDEN; i++) {
        int32_t x = them[i];
        if (x < 0) x = 0;
        raw += (int64_t)x * W.w2[HIDDEN + i];
    }
#endif
    constexpr int64_t DIV = int64_t(QA16) * QA16;
    int64_t adj = raw >= 0 ? raw + DIV / 2 : raw - DIV / 2;
    return (int)(adj / DIV);
}

// General int16 output (clamps both ends, 64-bit accumulation).
int output16(const Accumulator& acc, int stm) {
    const int16_t* us = acc.s[stm & 1];
    const int16_t* them = acc.s[(stm & 1) ^ 1];
    int64_t raw = W.b2;
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmax = _mm256_set1_epi16(short(ACC16_MAX));
    __m256i slo = _mm256_setzero_si256();
    __m256i shi = _mm256_setzero_si256();
    auto dot16 = [&](const int16_t* xarr, const int16_t* warr) {
        __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(xarr));
        x = _mm256_min_epi16(_mm256_max_epi16(x, zero), vmax);
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(warr));
        __m256i p = _mm256_madd_epi16(x, w); // 8 int32 partial sums (no overflow: <= 2*32761*32767)
        __m128i plo = _mm256_castsi256_si128(p);
        __m128i phi = _mm256_extracti128_si256(p, 1);
        slo = _mm256_add_epi64(slo, _mm256_cvtepi32_epi64(plo));
        shi = _mm256_add_epi64(shi, _mm256_cvtepi32_epi64(phi));
    };
    for (int i = 0; i < HIDDEN; i += 16) dot16(us + i, W.w2 + i);
    for (int i = 0; i < HIDDEN; i += 16) dot16(them + i, W.w2 + HIDDEN + i);
    slo = _mm256_add_epi64(slo, shi);
    alignas(32) int64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), slo);
    raw += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
    for (int i = 0; i < HIDDEN; i++) {
        int32_t x = us[i];
        x = x < 0 ? 0 : (x > ACC16_MAX ? ACC16_MAX : x);
        raw += (int64_t)x * W.w2[i];
    }
    for (int i = 0; i < HIDDEN; i++) {
        int32_t x = them[i];
        x = x < 0 ? 0 : (x > ACC16_MAX ? ACC16_MAX : x);
        raw += (int64_t)x * W.w2[HIDDEN + i];
    }
#endif
    constexpr int64_t DIV = int64_t(QA16) * QA16;
    int64_t adj = raw >= 0 ? raw + DIV / 2 : raw - DIV / 2;
    return (int)(adj / DIV);
}

} // namespace

bool load_embedded() {
    loaded_ = false;
    source_ = "embedded";
    return parse_net(kNnueNet, sizeof(kNnueNet));
}

bool load_file(const char* path) {
    if (!path || !*path) return false;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamoff sz = f.tellg();
    if (sz != std::streamoff(kFileBytes)) return false;
    std::vector<unsigned char> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    if (!parse_net(buf.data(), buf.size())) return false;
    source_ = path;
    return true;
}

const char* source() { return source_.c_str(); }
bool absolute() { return absolute_; }
int residual_clamp() { return clamp_; }
bool small16() { return small16_; }

bool loaded() { return loaded_; }
bool enabled() { return loaded_ && useNnue_; }
void set_enabled(bool on) {
    useNnue_ = on;
    tracking_ = on && loaded_;
}

void set_tracking(bool on) { tracking_ = on && loaded_; }
bool tracking() { return tracking_; }

void refresh(Accumulator& acc, const Piece board[64]) {
    if (!loaded_) return;
    if (small16_) {
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < HIDDEN; i++) acc.s[s][i] = W.b1[i];
        for (int sq = 0; sq < 64; sq++) {
            Piece p = board[sq];
            if (p != NO_PIECE) add_piece16(acc, pc_index(p), sq);
        }
    } else {
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < HIDDEN; i++) acc.v[s][i] = W.b1[i];
        for (int sq = 0; sq < 64; sq++) {
            Piece p = board[sq];
            if (p != NO_PIECE) add_piece32(acc, pc_index(p), sq);
        }
    }
}

void update(Accumulator& acc, const Piece before[64], const Piece after[64]) {
    if (!tracking_) return;
    for (int sq = 0; sq < 64; sq++) {
        Piece oldP = before[sq], newP = after[sq];
        if (oldP == newP) continue;
        if (oldP != NO_PIECE) {
            if (small16_) sub_piece16(acc, pc_index(oldP), sq);
            else sub_piece32(acc, pc_index(oldP), sq);
        }
        if (newP != NO_PIECE) {
            if (small16_) add_piece16(acc, pc_index(newP), sq);
            else add_piece32(acc, pc_index(newP), sq);
        }
    }
}

void add_piece_acc(Accumulator& acc, Piece p, int sq) {
    if (!loaded_) return;
    if (small16_) add_piece16(acc, pc_index(p), sq);
    else add_piece32(acc, pc_index(p), sq);
}

void sub_piece_acc(Accumulator& acc, Piece p, int sq) {
    if (!loaded_) return;
    if (small16_) sub_piece16(acc, pc_index(p), sq);
    else sub_piece32(acc, pc_index(p), sq);
}

void apply_terms(Accumulator& acc, const DeltaTerm* terms, int n) {
    if (!loaded_ || n <= 0) return;
    if (small16_) apply_terms16(acc, terms, n);
    else apply_terms32(acc, terms, n);
}

int output(const Accumulator& acc, int stm) {
    if (!loaded_) return 0;
    if (!small16_) return output32(acc, stm);
    return fast16_ ? output16_fast(acc, stm) : output16(acc, stm);
}

} // namespace NNUE
