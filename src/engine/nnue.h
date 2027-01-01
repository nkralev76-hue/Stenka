// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// NNUE inference for Stenka (768 -> hidden -> 1, residual / absolute; hidden = 256 or 512).
// Supported network kinds:
//   SMR\1 : residual added to HCE, clamped to +-50  (legacy, int32 acc, QA=255)
//   SMR\2 : residual added to HCE, clamped to +-400 (int32 acc, QA=255)
//   SMA\1 : absolute evaluation, replaces HCE       (int32 acc, QA=255)
//   SMr\1 : residual +-400, int16 accumulator, QA=181 (fast path)
//   SMa\1 : absolute,       int16 accumulator, QA=181 (fast path)
//   SMb\8 : residual +-400, int16 acc QA=181, ClampedReLU, 8 material output buckets
//   SMs\1 : residual +-400, int16 acc QA=181, SCReLU, 1 output bucket (int32 output weights)
//   SMs\8 : residual +-400, int16 acc QA=181, SCReLU, 8 material output buckets
//   SNN\1 : container with a 16-byte header (act, material output buckets, king buckets,
//           hidden size 256/512, clamp), see nnue.cpp for the layout. Supports K = 1/2/4/8
//           king buckets; the bucket is chosen from the perspective's own king square.
//   SNC\1 : SCReLU container (qa/qo quantization, int16 w2, output scale 400), same
//           output/king buckets and hidden size as SNN\1, see nnue.cpp for the layout.
// Output buckets are selected by piece count: bucket = min(B-1, (32 - pieces) * B / 32).
#pragma once
#include "bitboard.h"
#include <cstdint>

namespace NNUE {

constexpr int FEAT = 768;
constexpr int HIDDEN_STD = 256; // hidden size of the legacy fixed-layout formats
constexpr int HIDDEN_MAX = 512; // largest hidden layer accepted in SNN\1 / SNC\1
constexpr int QA = 255;       // legacy int32-accumulator quantization
constexpr int ACC_MAX = QA * QA;
constexpr int QA16 = 181;     // int16-accumulator quantization (181*181 = 32761 <= 32767)
constexpr int ACC16_MAX = QA16 * QA16;
constexpr int RESIDUAL_CLAMP = 50;
constexpr int OUT_BUCKETS_MAX = 8;
constexpr int KING_BUCKETS_MAX = 8;

struct Accumulator {
    union {
        alignas(64) int32_t v[2][HIDDEN_MAX];
        alignas(64) int16_t s[2][HIDDEN_MAX];
    };
    int16_t kb[2] = {0, 0}; // king bucket per perspective (0 for king-blind nets)
    int16_t pad[2] = {0, 0};
};

// A signed single-piece feature delta applied to the accumulator.
struct DeltaTerm {
    Piece p;
    Square sq;
    int sign;  // +1 add, -1 subtract
};

// Loads the network embedded in the binary. Returns false (and keeps NNUE off)
// if the blob is missing or malformed.
bool load_embedded();

// Loads a network file. On failure the previous network is kept.
bool load_file(const char* path);
const char* source();          // "embedded" or the last file path loaded
bool absolute();               // true when the net replaces HCE completely
int residual_clamp();          // clamp for residual networks
bool small16();                // true when the loaded net uses the int16 accumulator
bool screlu();                 // true for SMs/SNN SCReLU networks (squared ClampedReLU)
bool snc();                    // true for SNC\1 SCReLU networks (qa/qo quantization)
int output_buckets();          // 1 or 8 material output buckets
int king_buckets();            // 1, 2, 4 or 8 king buckets
int hidden();                  // hidden layer size (256 or 512)

bool loaded();
bool enabled();
void set_enabled(bool on);

// Accumulator maintenance follows make/unmake only while tracking is on.
void set_tracking(bool on);
bool tracking();

void refresh(Accumulator& acc, const Piece board[64]);
// Recompute only one perspective (used when that perspective's king changes bucket).
void refresh_persp(Accumulator& acc, const Piece board[64], int persp);
// Called after a king move of color persp; rebuilds that perspective only if the
// king bucket actually changed (no-op for king-blind nets).
void on_king_move(Accumulator& acc, const Piece board[64], int persp);
void update(Accumulator& acc, const Piece before[64], const Piece after[64]);
// Single-piece deltas.
void add_piece_acc(Accumulator& acc, Piece p, int sq);
void sub_piece_acc(Accumulator& acc, Piece p, int sq);
// Fused multi-piece delta (one pass over the accumulator). Used by make_move
// and unmake_move (with the signs reversed), so no accumulator snapshot is needed.
void apply_terms(Accumulator& acc, const DeltaTerm* terms, int n);

// Network output in centipawns from the side-to-move's point of view.
// pieceCount = number of pieces on the board (popcount of occupancy); it selects
// the material output bucket for bucketed networks.
int output(const Accumulator& acc, int stm, int pieceCount);

} // namespace NNUE
