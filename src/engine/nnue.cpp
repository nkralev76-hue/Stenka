// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// NNUE inference for Stenka (768 -> hidden -> 1, residual / absolute; hidden = 256 or 512).
#include "nnue.h"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace NNUE {

namespace {

// File formats (little endian, 4-byte magic first):
//   legacy SMR/SMA/SMr/SMa: int16 w1[768][256] | int16 b1[256] | int16 w2[512] | int32 b2
//   SMb\8 : int16 w1[768][256] | int16 b1[256] | int16 w2[8][512] | int32 b2[8]
//   SMs\1 : int16 w1[768][256] | int16 b1[256] | int32 w2[1][512] | int32 b2[1]
//   SMs\8 : int16 w1[768][256] | int16 b1[256] | int32 w2[8][512] | int32 b2[8]
//   SNN\1 : 16-byte header  "SNN\1" | u8 act | u8 outBuckets | u8 kingBuckets | u8 pad |
//                           u16 hidden | u16 pad | i32 clamp
//           followed by     int16 w1[kingBuckets*768][hidden] | int16 b1[hidden] |
//                           w2[outBuckets][2*hidden] (int16 for relu, int32 for screlu) |
//                           int32 b2[outBuckets]
//   SNC\1 : 16-byte header  "SNC\1" | u8 pad | u8 outBuckets | u8 kingBuckets | u8 pad |
//                           u16 hidden | u16 qa | u16 qo | u16 pad
//           followed by     int16 w1[kingBuckets*768][hidden] | int16 b1[hidden] |
//                           int16 w2[outBuckets][2*hidden] | int32 b2[outBuckets]
//           SCReLU with qa/qo quantization: acc int16, x = clamp(acc,0,qa), h = x*x,
//           out = round((b2 + sum h*w2) * 400 / (qa^2 * qo)) centipawns
//   SNN\1 / SNC\1 accept hidden = 256 or 512; all legacy formats are fixed at 256.
// Magic: "SMR\1" residual +-50, "SMR\2" residual +-400, "SMA\1" absolute
//        (all int32 accumulator, QA=255);
//        "SMr\1" residual +-400, "SMa\1" absolute (int16 accumulator, QA=181);
//        "SMb\8" ClampedReLU + 8 output buckets, "SMs\1"/"SMs\8" SCReLU with 1/8 buckets
//        (int16 accumulator, QA=181, residual +-400).
// Feature layout: 768 = (colour * 6 + pieceType) * 64 + square, per perspective,
// where perspective 1 mirrors colours and flips the square vertically.
// King buckets (SNN1/SNC1): the bucket is derived from the perspective's own king square k
// (white king for perspective 0, black king ^ 56 for perspective 1):
//   f4 = min(file(k), 7 - file(k)), r = rank(k)
//   K=2: f4 >> 1, K=4: f4, K=8: f4 + 4 * (r >= 4).
// Output buckets: bucket = min(B-1, (32 - pieceCount) * B / 32).
struct Weights {
    std::vector<int16_t> w1;     // [(kingBucket * 768 + feature) * hidden + h]
    std::vector<int16_t> b1;     // [hidden]
    std::vector<int16_t> w2;     // [outBucket][2 * hidden] int16 output layer (legacy + relu + SNC)
    std::vector<int32_t> b2;     // [outBucket] (legacy + relu + SNC)
    std::vector<int32_t> w2_32;  // [outBucket][2 * hidden] int32 output layer (legacy SCReLU)
    std::vector<int32_t> b2_32;  // [outBucket]
};

Weights W;
bool loaded_ = false;
bool useNnue_ = true;  // NNUE evaluation is enabled by default (disable with UseNNUE false)
bool tracking_ = false;
bool absolute_ = false;
bool small16_ = false;
bool fast16_ = false;  // int16 accumulator proven in range and int32 output sum provably safe
bool screlu_ = false;
bool snc_ = false;     // SNC\1: SCReLU with qa/qo quantization (Crime-style)
int sncQa_ = QA16;
int sncQo_ = 256;
int buckets_ = 1;
int kingBuckets_ = 1;
int hidden_ = HIDDEN_STD;
int clamp_ = RESIDUAL_CLAMP;
std::string source_ = "embedded";

#include "nnue_net.inc"

constexpr size_t kHeaderBytes = 4;

inline int compute_king_bucket(int ksqInPersp) {
    if (kingBuckets_ <= 1) return 0;
    const int f = ksqInPersp & 7;
    const int r = ksqInPersp >> 3;
    const int f4 = f < 7 - f ? f : 7 - f;
    if (kingBuckets_ == 2) return f4 >> 1;
    if (kingBuckets_ == 4) return f4;
    return f4 + 4 * (r >= 4 ? 1 : 0);
}

inline bool valid_hidden(int h) { return h == 256 || h == 512; }

bool parse_net(const unsigned char* data, size_t n) {
    if (n < kHeaderBytes) return false;
    bool abs = false, small = false, screlu = false;
    int clamp = RESIDUAL_CLAMP;
    int buckets = 1;
    int kingBuckets = 1;
    bool snc = false;
    int sncQa = QA16;
    int sncQo = 256;
    int hidden = HIDDEN_STD;
    Weights T; // staging buffer so a failed load never corrupts the active net

    if (n >= 4 && data[0] == 'S' && data[1] == 'N' && data[2] == 'C' && data[3] == 1) {
        if (n < 16) return false;
        const int outK = data[5];
        const int kingK = data[6];
        hidden = int(data[8]) | (int(data[9]) << 8);
        const int qa = int(data[10]) | (int(data[11]) << 8);
        const int qo = int(data[12]) | (int(data[13]) << 8);
        if (outK != 1 && outK != 8) return false;
        if (!(kingK == 1 || kingK == 2 || kingK == 4 || kingK == 8)) return false;
        if (!valid_hidden(hidden) || qa < 1 || qa > 181 || qo < 1 || qo > 32767) return false;
        const size_t w1n = size_t(kingK) * FEAT * hidden;
        const size_t w2n = size_t(outK) * 2 * hidden;
        const size_t w1b = w1n * sizeof(int16_t);
        const size_t b1b = size_t(hidden) * sizeof(int16_t);
        const size_t w2b = w2n * sizeof(int16_t);
        const size_t b2b = size_t(outK) * sizeof(int32_t);
        if (n != 16 + w1b + b1b + w2b + b2b) return false;
        const unsigned char* p = data + 16;
        T.w1.resize(w1n);
        std::memcpy(T.w1.data(), p, w1b); p += w1b;
        T.b1.resize(hidden);
        std::memcpy(T.b1.data(), p, b1b); p += b1b;
        T.w2.resize(w2n);
        std::memcpy(T.w2.data(), p, w2b); p += w2b;
        T.b2.resize(outK);
        std::memcpy(T.b2.data(), p, b2b);
        abs = false;
        clamp = 400;
        small = true;
        screlu = false;
        snc = true;
        buckets = outK;
        kingBuckets = kingK;
        sncQa = qa;
        sncQo = qo;
    } else if (data[0] == 'S' && data[1] == 'N' && data[2] == 'N' && data[3] == 1) {
        if (n < 16) return false;
        const int actK = data[4];
        const int outK = data[5];
        const int kingK = data[6];
        hidden = int(data[8]) | (int(data[9]) << 8);
        int32_t clampH = 0;
        std::memcpy(&clampH, data + 12, 4);
        if (actK > 1 || (outK != 1 && outK != 8)) return false;
        if (!(kingK == 1 || kingK == 2 || kingK == 4 || kingK == 8)) return false;
        if (!valid_hidden(hidden) || clampH < 0 || clampH > 2000) return false;
        const size_t w1n = size_t(kingK) * FEAT * hidden;
        const size_t w2n = size_t(outK) * 2 * hidden;
        const size_t w1b = w1n * sizeof(int16_t);
        const size_t b1b = size_t(hidden) * sizeof(int16_t);
        const size_t w2item = actK ? sizeof(int32_t) : sizeof(int16_t);
        const size_t w2b = w2n * w2item;
        const size_t b2b = size_t(outK) * sizeof(int32_t);
        if (n != 16 + w1b + b1b + w2b + b2b) return false;
        const unsigned char* p = data + 16;
        T.w1.resize(w1n);
        std::memcpy(T.w1.data(), p, w1b); p += w1b;
        T.b1.resize(hidden);
        std::memcpy(T.b1.data(), p, b1b); p += b1b;
        if (actK) {
            T.w2_32.resize(w2n);
            std::memcpy(T.w2_32.data(), p, w2b); p += w2b;
            T.b2_32.resize(outK);
            std::memcpy(T.b2_32.data(), p, b2b);
        } else {
            T.w2.resize(w2n);
            std::memcpy(T.w2.data(), p, w2b); p += w2b;
            T.b2.resize(outK);
            std::memcpy(T.b2.data(), p, b2b);
        }
        abs = (clampH == 0);
        clamp = int(clampH);
        small = true;
        screlu = (actK == 1);
        buckets = outK;
        kingBuckets = kingK;
    } else {
        if (data[0] != 'S' || data[1] != 'M') return false;
        const char kind = char(data[2]);
        const unsigned char ver = data[3];
        bool reluBuckets = false;
        if (kind == 'R' && ver == 1) { clamp = 50; }
        else if (kind == 'R' && ver == 2) { clamp = 400; }
        else if (kind == 'A' && ver == 1) { abs = true; clamp = 0; }
        else if (kind == 'r' && ver == 1) { small = true; clamp = 400; }
        else if (kind == 'a' && ver == 1) { small = true; abs = true; clamp = 0; }
        else if (kind == 'b' && ver == 8) { small = true; clamp = 400; buckets = 8; reluBuckets = true; }
        else if (kind == 's' && (ver == 1 || ver == 8)) { small = true; clamp = 400; buckets = int(ver); screlu = true; }
        else return false;

        hidden = HIDDEN_STD;
        const size_t w1n = size_t(FEAT) * hidden;
        const size_t w2item = screlu ? sizeof(int32_t) : sizeof(int16_t);
        const size_t w2rows = (screlu || reluBuckets) ? size_t(buckets) : 1;
        const size_t w2n = w2rows * 2 * hidden;
        const size_t b2n = (screlu || reluBuckets) ? size_t(buckets) : 1;
        const size_t w1b = w1n * sizeof(int16_t);
        const size_t b1b = size_t(hidden) * sizeof(int16_t);
        const size_t w2b = w2n * w2item;
        const size_t b2b = b2n * sizeof(int32_t);
        if (n != kHeaderBytes + w1b + b1b + w2b + b2b) return false;
        const unsigned char* p = data + kHeaderBytes;
        T.w1.resize(w1n);
        std::memcpy(T.w1.data(), p, w1b); p += w1b;
        T.b1.resize(hidden);
        std::memcpy(T.b1.data(), p, b1b); p += b1b;
        if (screlu) {
            T.w2_32.resize(w2n);
            std::memcpy(T.w2_32.data(), p, w2b); p += w2b;
            T.b2_32.resize(b2n);
            std::memcpy(T.b2_32.data(), p, b2b);
        } else if (reluBuckets) {
            T.w2.resize(w2n);
            std::memcpy(T.w2.data(), p, w2b); p += w2b;
            T.b2.resize(b2n);
            std::memcpy(T.b2.data(), p, b2b);
        } else {
            T.w2.resize(w2n);
            std::memcpy(T.w2.data(), p, w2b); p += w2b;
            T.b2.resize(1);
            std::memcpy(T.b2.data(), p, sizeof(int32_t));
        }
    }

    // Safety certificates:
    //  1) |acc[h]| <= 32 * max|w1| + max|b1| <= ACC16_MAX  (int16 accumulator cannot overflow;
    //     for ClampedReLU the upper activation clamp is also a no-op)
    //  2) ClampedReLU int16 fast path: 64-neuron groups, 8 products per int32 lane
    //     -> 8 * ACC16_MAX * max|w2| <= INT32_MAX, and hidden must be a multiple of 64
    //  3) SNC\1 SCReLU output: per int32 lane 2 * (2 * hidden / 16) = hidden / 4 products
    //     -> (hidden / 4) * qa^2 * max|w2| <= INT32_MAX
    //  4) SCReLU int64 output dot product cannot overflow (including rounding margin)
    int64_t maxW1 = 0, maxB1 = 0, maxW2 = 0, maxW2_32 = 0, maxB2_32 = 0;
    for (int16_t v : T.w1) maxW1 = std::max(maxW1, std::abs((long long)v));
    for (int16_t v : T.b1) maxB1 = std::max(maxB1, std::abs((long long)v));
    if (screlu) {
        for (int32_t v : T.w2_32) maxW2_32 = std::max(maxW2_32, std::abs((long long)v));
        for (int32_t v : T.b2_32) maxB2_32 = std::max(maxB2_32, std::abs((long long)v));
    } else {
        for (int16_t v : T.w2) maxW2 = std::max(maxW2, std::abs((long long)v));
    }

    if (small && int64_t(32) * maxW1 + maxB1 > ACC16_MAX) return false;
    if (snc) {
        const int64_t qa2 = int64_t(sncQa) * sncQa;
        if (int64_t(hidden / 4) * qa2 * maxW2 > INT32_MAX) return false; // AVX2 int32 lane bound
    }
    bool fast = false;
    if (small) {
        if (!screlu) {
            fast = (hidden % 64 == 0) && (int64_t(8) * ACC16_MAX * maxW2 <= INT32_MAX);
        } else {
            const int64_t DIV = int64_t(ACC16_MAX) * ACC16_MAX;
            const int64_t coef = int64_t(2 * hidden) * ACC16_MAX * ACC16_MAX;
            const int64_t b2part = maxB2_32 * ACC16_MAX;
            if (b2part > INT64_MAX - DIV - 1) return false;
            const int64_t room = INT64_MAX - DIV - 1 - b2part;
            if (maxW2_32 > room / coef) return false;
        }
    }

    W = std::move(T);
    absolute_ = abs;
    small16_ = small;
    fast16_ = fast;
    screlu_ = screlu;
    snc_ = snc;
    sncQa_ = sncQa;
    sncQo_ = sncQo;
    buckets_ = buckets;
    kingBuckets_ = kingBuckets;
    hidden_ = hidden;
    clamp_ = clamp;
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

// All inference kernels are instantiated for the two supported hidden sizes so the
// compiler can unroll every loop with a compile-time trip count.
template <int H>
struct Kern {
    static inline const int16_t* row(int pc, int sq, int persp, int kb) {
        return W.w1.data() + (size_t(kb) * FEAT + feat_index(pc, sq, persp)) * H;
    }
    static inline const int16_t* w2row(int bucket) {
        return W.w2.data() + size_t(bucket) * 2 * H;
    }
    static inline const int32_t* w2row32(int bucket) {
        return W.w2_32.data() + size_t(bucket) * 2 * H;
    }

    // ---- int32 accumulator (QA=255) ----
    static inline void add_piece32(Accumulator& a, int pc, int sq) {
        const int16_t* r0 = row(pc, sq, 0, a.kb[0]);
        const int16_t* r1 = row(pc, sq, 1, a.kb[1]);
        int32_t* v0 = a.v[0];
        int32_t* v1 = a.v[1];
#if defined(__AVX2__)
        for (int i = 0; i < H; i += 8) {
            __m256i w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i)));
            __m256i w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i)));
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v0 + i));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1 + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(v0 + i), _mm256_add_epi32(a0, w0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(v1 + i), _mm256_add_epi32(a1, w1));
        }
#else
        for (int i = 0; i < H; i++) {
            v0[i] += r0[i];
            v1[i] += r1[i];
        }
#endif
    }

    static inline void sub_piece32(Accumulator& a, int pc, int sq) {
        const int16_t* r0 = row(pc, sq, 0, a.kb[0]);
        const int16_t* r1 = row(pc, sq, 1, a.kb[1]);
        int32_t* v0 = a.v[0];
        int32_t* v1 = a.v[1];
#if defined(__AVX2__)
        for (int i = 0; i < H; i += 8) {
            __m256i w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i)));
            __m256i w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i)));
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v0 + i));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(v1 + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(v0 + i), _mm256_sub_epi32(a0, w0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(v1 + i), _mm256_sub_epi32(a1, w1));
        }
#else
        for (int i = 0; i < H; i++) {
            v0[i] -= r0[i];
            v1[i] -= r1[i];
        }
#endif
    }

    // Fused int32 delta: applies up to 4 terms in one pass.
    static void apply_terms32(Accumulator& a, const DeltaTerm* t, int n) {
        const int16_t* r[4][2];
        int sign[4];
        const int kb0 = a.kb[0], kb1 = a.kb[1];
        for (int k = 0; k < n; k++) {
            const int pc = pc_index(t[k].p);
            const int sq = int(t[k].sq);
            r[k][0] = row(pc, sq, 0, kb0);
            r[k][1] = row(pc, sq, 1, kb1);
            sign[k] = t[k].sign;
        }
        int32_t* v0 = a.v[0];
        int32_t* v1 = a.v[1];
#if defined(__AVX2__)
        for (int i = 0; i < H; i += 8) {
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
        for (int i = 0; i < H; i++) {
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
    static inline void add_piece16(Accumulator& a, int pc, int sq) {
        const int16_t* r0 = row(pc, sq, 0, a.kb[0]);
        const int16_t* r1 = row(pc, sq, 1, a.kb[1]);
        int16_t* s0 = a.s[0];
        int16_t* s1 = a.s[1];
#if defined(__AVX2__)
        for (int i = 0; i < H; i += 16) {
            __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i));
            __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i));
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(s0 + i), _mm256_add_epi16(a0, w0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(s1 + i), _mm256_add_epi16(a1, w1));
        }
#else
        for (int i = 0; i < H; i++) {
            s0[i] = int16_t(s0[i] + r0[i]);
            s1[i] = int16_t(s1[i] + r1[i]);
        }
#endif
    }

    static inline void sub_piece16(Accumulator& a, int pc, int sq) {
        const int16_t* r0 = row(pc, sq, 0, a.kb[0]);
        const int16_t* r1 = row(pc, sq, 1, a.kb[1]);
        int16_t* s0 = a.s[0];
        int16_t* s1 = a.s[1];
#if defined(__AVX2__)
        for (int i = 0; i < H; i += 16) {
            __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i));
            __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i));
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(s0 + i), _mm256_sub_epi16(a0, w0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(s1 + i), _mm256_sub_epi16(a1, w1));
        }
#else
        for (int i = 0; i < H; i++) {
            s0[i] = int16_t(s0[i] - r0[i]);
            s1[i] = int16_t(s1[i] - r1[i]);
        }
#endif
    }

    // Fused int16 delta: applies up to 4 terms in one pass.
    static void apply_terms16(Accumulator& a, const DeltaTerm* t, int n) {
        const int16_t* r[4][2];
        int sign[4];
        const int kb0 = a.kb[0], kb1 = a.kb[1];
        for (int k = 0; k < n; k++) {
            const int pc = pc_index(t[k].p);
            const int sq = int(t[k].sq);
            r[k][0] = row(pc, sq, 0, kb0);
            r[k][1] = row(pc, sq, 1, kb1);
            sign[k] = t[k].sign;
        }
        int16_t* s0 = a.s[0];
        int16_t* s1 = a.s[1];
#if defined(__AVX2__)
        for (int i = 0; i < H; i += 16) {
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
        for (int i = 0; i < H; i++) {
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

    static int output32(const Accumulator& acc, int stm) {
        const int32_t* us = acc.v[stm & 1];
        const int32_t* them = acc.v[(stm & 1) ^ 1];
        const int16_t* w2u = w2row(0);
        const int16_t* w2t = w2u + H;
        int64_t raw = W.b2[0];
#if defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax = _mm256_set1_epi32(ACC_MAX);
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        for (int i = 0; i < H; i += 8) {
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(us + i));
            x = _mm256_min_epi32(_mm256_max_epi32(x, zero), vmax);
            __m256i w = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2u + i)));
            s0 = _mm256_add_epi64(s0, _mm256_mul_epi32(x, w));
            s1 = _mm256_add_epi64(s1, _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(w, 32)));
        }
        for (int i = 0; i < H; i += 8) {
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(them + i));
            x = _mm256_min_epi32(_mm256_max_epi32(x, zero), vmax);
            __m256i w = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2t + i)));
            s0 = _mm256_add_epi64(s0, _mm256_mul_epi32(x, w));
            s1 = _mm256_add_epi64(s1, _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(w, 32)));
        }
        s0 = _mm256_add_epi64(s0, s1);
        alignas(32) int64_t tmp[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), s0);
        raw += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
        for (int i = 0; i < H; i++) {
            int32_t x = us[i];
            x = x < 0 ? 0 : (x > ACC_MAX ? ACC_MAX : x);
            raw += (int64_t)x * w2u[i];
        }
        for (int i = 0; i < H; i++) {
            int32_t x = them[i];
            x = x < 0 ? 0 : (x > ACC_MAX ? ACC_MAX : x);
            raw += (int64_t)x * w2t[i];
        }
#endif
        constexpr int64_t DIV = int64_t(QA) * QA;
        int64_t adj = raw >= 0 ? raw + DIV / 2 : raw - DIV / 2;
        return (int)(adj / DIV);
    }

    // Fast int16 output: activation upper clamp is skipped (provably a no-op) and
    // madd results are accumulated in int32 lanes within 64-neuron groups
    // (provably overflow-free for the declared w2 bound), widened to int64 per group.
    static int output16_fast(const Accumulator& acc, int stm, int bucket) {
        const int16_t* us = acc.s[stm & 1];
        const int16_t* them = acc.s[(stm & 1) ^ 1];
        const int16_t* w2u = w2row(bucket);
        const int16_t* w2t = w2u + H;
        int64_t raw = W.b2[bucket];
#if defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        __m256i lo = _mm256_setzero_si256();
        __m256i hi = _mm256_setzero_si256();
        for (int g = 0; g < H; g += 64) {
            __m256i su = _mm256_setzero_si256();
            __m256i sh = _mm256_setzero_si256();
            for (int i = g; i < g + 64; i += 16) {
                __m256i x = _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(us + i)), zero);
                __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2u + i));
                su = _mm256_add_epi32(su, _mm256_madd_epi16(x, w));
                __m256i y = _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(them + i)), zero);
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2t + i));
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
        for (int i = 0; i < H; i++) {
            int32_t x = us[i];
            if (x < 0) x = 0;
            raw += (int64_t)x * w2u[i];
        }
        for (int i = 0; i < H; i++) {
            int32_t x = them[i];
            if (x < 0) x = 0;
            raw += (int64_t)x * w2t[i];
        }
#endif
        constexpr int64_t DIV = int64_t(QA16) * QA16;
        int64_t adj = raw >= 0 ? raw + DIV / 2 : raw - DIV / 2;
        return (int)(adj / DIV);
    }

    // General int16 ClampedReLU output (clamps both ends, 64-bit accumulation).
    static int output16(const Accumulator& acc, int stm, int bucket) {
        const int16_t* us = acc.s[stm & 1];
        const int16_t* them = acc.s[(stm & 1) ^ 1];
        const int16_t* w2u = w2row(bucket);
        const int16_t* w2t = w2u + H;
        int64_t raw = W.b2[bucket];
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
        for (int i = 0; i < H; i += 16) dot16(us + i, w2u + i);
        for (int i = 0; i < H; i += 16) dot16(them + i, w2t + i);
        slo = _mm256_add_epi64(slo, shi);
        alignas(32) int64_t tmp[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), slo);
        raw += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
        for (int i = 0; i < H; i++) {
            int32_t x = us[i];
            x = x < 0 ? 0 : (x > ACC16_MAX ? ACC16_MAX : x);
            raw += (int64_t)x * w2u[i];
        }
        for (int i = 0; i < H; i++) {
            int32_t x = them[i];
            x = x < 0 ? 0 : (x > ACC16_MAX ? ACC16_MAX : x);
            raw += (int64_t)x * w2t[i];
        }
#endif
        constexpr int64_t DIV = int64_t(QA16) * QA16;
        int64_t adj = raw >= 0 ? raw + DIV / 2 : raw - DIV / 2;
        return (int)(adj / DIV);
    }

    // SCReLU output: hidden h = clamp(acc, 0, ACC16_MAX)^2 (int32/exact, <= 32761^2 < 2^31),
    // output = (b2q * QA^2 + sum h[us]*w2u + sum h[them]*w2t) / QA^4 with int64 accumulation.
    static int outputScrelu(const Accumulator& acc, int stm, int bucket) {
        const int16_t* us = acc.s[stm & 1];
        const int16_t* them = acc.s[(stm & 1) ^ 1];
        const int32_t* w2u = w2row32(bucket);
        const int32_t* w2t = w2u + H;
        int64_t raw = int64_t(W.b2_32[bucket]) * ACC16_MAX;
#if defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax = _mm256_set1_epi32(ACC16_MAX);
        __m256i lo = _mm256_setzero_si256();
        __m256i hi = _mm256_setzero_si256();
        auto dot = [&](const int16_t* xarr, const int32_t* warr) {
            for (int i = 0; i < H; i += 8) {
                __m256i x = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(xarr + i)));
                x = _mm256_min_epi32(_mm256_max_epi32(x, zero), vmax);
                __m256i x2 = _mm256_mullo_epi32(x, x); // exact: x^2 <= 1,073,282,721 < 2^31
                __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(warr + i));
                lo = _mm256_add_epi64(lo, _mm256_mul_epi32(x2, w));
                hi = _mm256_add_epi64(hi, _mm256_mul_epi32(_mm256_srli_epi64(x2, 32), _mm256_srli_epi64(w, 32)));
            }
        };
        dot(us, w2u);
        dot(them, w2t);
        lo = _mm256_add_epi64(lo, hi);
        alignas(32) int64_t tmp[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), lo);
        raw += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
        for (int i = 0; i < H; i++) {
            int32_t x = us[i];
            if (x < 0) x = 0;
            else if (x > ACC16_MAX) x = ACC16_MAX;
            raw += int64_t(x) * x * w2u[i];
        }
        for (int i = 0; i < H; i++) {
            int32_t x = them[i];
            if (x < 0) x = 0;
            else if (x > ACC16_MAX) x = ACC16_MAX;
            raw += int64_t(x) * x * w2t[i];
        }
#endif
        constexpr int64_t DIV = int64_t(ACC16_MAX) * ACC16_MAX; // QA^4
        int64_t adj = raw >= 0 ? raw + DIV / 2 : raw - DIV / 2;
        return (int)(adj / DIV);
    }

    // SNC\1 SCReLU (Crime-style quantization): x = clamp(acc, 0, qa), h = x*x (<= 181^2),
    // out = round((b2 + sum h*w2) * 400 / (qa^2 * qo)) centipawns, int64 accumulation.
    static int outputSCN(const Accumulator& acc, int stm, int bucket) {
        const int16_t* us = acc.s[stm & 1];
        const int16_t* them = acc.s[(stm & 1) ^ 1];
        const int16_t* w2u = w2row(bucket);
        const int16_t* w2t = w2u + H;
        int64_t raw = W.b2[bucket];
#if defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax = _mm256_set1_epi16((short)sncQa_);
        __m256i sum = zero;
        auto dot = [&](const int16_t* xarr, const int16_t* warr) {
            for (int i = 0; i < H; i += 16) {
                __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xarr + i));
                x = _mm256_min_epi16(_mm256_max_epi16(x, zero), vmax);
                x = _mm256_mullo_epi16(x, x); // <= 181^2 = 32761 < 32768, non-negative
                __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(warr + i));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, w)); // lane bound certified in parse_net
            }
        };
        dot(us, w2u);
        dot(them, w2t);
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (int k = 0; k < 8; k++) raw += lanes[k];
#else
        for (int i = 0; i < H; i++) {
            int32_t x = us[i];
            if (x < 0) x = 0;
            else if (x > sncQa_) x = sncQa_;
            raw += int64_t(x) * x * w2u[i];
        }
        for (int i = 0; i < H; i++) {
            int32_t x = them[i];
            if (x < 0) x = 0;
            else if (x > sncQa_) x = sncQa_;
            raw += int64_t(x) * x * w2t[i];
        }
#endif
        constexpr int64_t SCALE = 400;
        const int64_t DIV = int64_t(sncQa_) * sncQa_ * sncQo_;
        const int64_t num = raw * SCALE;
        return (int)(num >= 0 ? (num + DIV / 2) / DIV : -((-num + DIV / 2) / DIV));
    }

    static void refresh(Accumulator& acc, const Piece board[64]) {
        int ksw = -1, ksb = -1;
        const Piece wk = make_piece(WHITE, KING), bk = make_piece(BLACK, KING);
        for (int sq = 0; sq < 64; sq++) {
            if (board[sq] == wk) ksw = sq;
            else if (board[sq] == bk) ksb = sq;
        }
        acc.kb[0] = int16_t(ksw >= 0 ? compute_king_bucket(ksw) : 0);
        acc.kb[1] = int16_t(ksb >= 0 ? compute_king_bucket(ksb ^ 56) : 0);
        if (small16_) {
            for (int i = 0; i < H; i++) {
                acc.s[0][i] = W.b1[i];
                acc.s[1][i] = W.b1[i];
            }
            for (int sq = 0; sq < 64; sq++) {
                Piece p = board[sq];
                if (p != NO_PIECE) add_piece16(acc, pc_index(p), sq);
            }
        } else {
            for (int i = 0; i < H; i++) {
                acc.v[0][i] = W.b1[i];
                acc.v[1][i] = W.b1[i];
            }
            for (int sq = 0; sq < 64; sq++) {
                Piece p = board[sq];
                if (p != NO_PIECE) add_piece32(acc, pc_index(p), sq);
            }
        }
    }

    static void refresh_persp(Accumulator& acc, const Piece board[64], int persp) {
        int ksq = -1;
        const Piece king = make_piece(persp ? BLACK : WHITE, KING);
        for (int sq = 0; sq < 64; sq++) {
            if (board[sq] == king) { ksq = sq; break; }
        }
        if (ksq < 0) return;
        const int kb = compute_king_bucket(persp ? (ksq ^ 56) : ksq);
        acc.kb[persp] = int16_t(kb);
        if (small16_) {
            int16_t* a = acc.s[persp];
            for (int i = 0; i < H; i++) a[i] = W.b1[i];
            for (int sq = 0; sq < 64; sq++) {
                Piece p = board[sq];
                if (p == NO_PIECE) continue;
                const int16_t* r = row(pc_index(p), sq, persp, kb);
#if defined(__AVX2__)
                for (int i = 0; i < H; i += 16) {
                    __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
                    __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + i));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(a + i), _mm256_add_epi16(v, w));
                }
#else
                for (int i = 0; i < H; i++) a[i] = int16_t(a[i] + r[i]);
#endif
            }
        } else {
            int32_t* a = acc.v[persp];
            for (int i = 0; i < H; i++) a[i] = W.b1[i];
            for (int sq = 0; sq < 64; sq++) {
                Piece p = board[sq];
                if (p == NO_PIECE) continue;
                const int16_t* r = row(pc_index(p), sq, persp, kb);
                for (int i = 0; i < H; i++) a[i] += r[i];
            }
        }
    }

    static int output(const Accumulator& acc, int stm, int pieceCount) {
        int b = 0;
        if (buckets_ > 1) {
            b = ((32 - pieceCount) * buckets_) >> 5;
            if (b < 0) b = 0;
            if (b >= buckets_) b = buckets_ - 1;
        }
        if (snc_) return outputSCN(acc, stm, b);
        if (screlu_) return outputScrelu(acc, stm, b);
        if (!small16_) return output32(acc, stm);
        return fast16_ ? output16_fast(acc, stm, b) : output16(acc, stm, b);
    }
};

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
    if (sz < std::streamoff(kHeaderBytes) || sz > std::streamoff(1 << 24)) return false; // up to 16 MiB (K=8, hidden 512 nets ~6.3 MiB)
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
bool screlu() { return screlu_; }
bool snc() { return snc_; }
int output_buckets() { return buckets_; }
int king_buckets() { return kingBuckets_; }
int hidden() { return hidden_; }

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
    if (hidden_ == 512) Kern<512>::refresh(acc, board);
    else Kern<256>::refresh(acc, board);
}

void refresh_persp(Accumulator& acc, const Piece board[64], int persp) {
    if (!loaded_ || (persp != 0 && persp != 1)) return;
    if (hidden_ == 512) Kern<512>::refresh_persp(acc, board, persp);
    else Kern<256>::refresh_persp(acc, board, persp);
}

void on_king_move(Accumulator& acc, const Piece board[64], int persp) {
    if (!loaded_ || kingBuckets_ <= 1 || (persp != 0 && persp != 1)) return;
    int ksq = -1;
    const Piece king = make_piece(persp ? BLACK : WHITE, KING);
    for (int sq = 0; sq < 64; sq++) {
        if (board[sq] == king) { ksq = sq; break; }
    }
    if (ksq < 0) return;
    const int kb = compute_king_bucket(persp ? (ksq ^ 56) : ksq);
    if (kb == acc.kb[persp]) return; // same bucket: the incremental king feature update suffices
    refresh_persp(acc, board, persp);
}

void add_piece_acc(Accumulator& acc, Piece p, int sq) {
    if (!loaded_) return;
    const int pc = pc_index(p);
    if (small16_) {
        if (hidden_ == 512) Kern<512>::add_piece16(acc, pc, sq);
        else Kern<256>::add_piece16(acc, pc, sq);
    } else {
        if (hidden_ == 512) Kern<512>::add_piece32(acc, pc, sq);
        else Kern<256>::add_piece32(acc, pc, sq);
    }
}

void sub_piece_acc(Accumulator& acc, Piece p, int sq) {
    if (!loaded_) return;
    const int pc = pc_index(p);
    if (small16_) {
        if (hidden_ == 512) Kern<512>::sub_piece16(acc, pc, sq);
        else Kern<256>::sub_piece16(acc, pc, sq);
    } else {
        if (hidden_ == 512) Kern<512>::sub_piece32(acc, pc, sq);
        else Kern<256>::sub_piece32(acc, pc, sq);
    }
}

void update(Accumulator& acc, const Piece before[64], const Piece after[64]) {
    if (!tracking_) return;
    for (int sq = 0; sq < 64; sq++) {
        Piece oldP = before[sq], newP = after[sq];
        if (oldP == newP) continue;
        if (oldP != NO_PIECE) sub_piece_acc(acc, oldP, sq);
        if (newP != NO_PIECE) add_piece_acc(acc, newP, sq);
    }
}

void apply_terms(Accumulator& acc, const DeltaTerm* terms, int n) {
    if (!loaded_ || n <= 0) return;
    if (hidden_ == 512) {
        if (small16_) Kern<512>::apply_terms16(acc, terms, n);
        else Kern<512>::apply_terms32(acc, terms, n);
        return;
    }
    if (small16_) Kern<256>::apply_terms16(acc, terms, n);
    else Kern<256>::apply_terms32(acc, terms, n);
}

int output(const Accumulator& acc, int stm, int pieceCount) {
    if (!loaded_) return 0;
    return hidden_ == 512 ? Kern<512>::output(acc, stm, pieceCount)
                          : Kern<256>::output(acc, stm, pieceCount);
}

} // namespace NNUE
