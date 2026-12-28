// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// NNUE inference for Stenka (768 -> 256 ClampedReLU -> 1).
// Supported network kinds (4-byte magic):
//   SMR\1 : residual added to HCE, clamped to +-50  (legacy, int32 acc, QA=255)
//   SMR\2 : residual added to HCE, clamped to +-400 (int32 acc, QA=255)
//   SMA\1 : absolute evaluation, replaces HCE       (int32 acc, QA=255)
//   SMr\1 : residual +-400, int16 accumulator, QA=181 (fast path)
//   SMa\1 : absolute,       int16 accumulator, QA=181 (fast path)
#pragma once
#include "bitboard.h"
#include <cstdint>

namespace NNUE {

constexpr int FEAT = 768;
constexpr int HIDDEN = 256;
constexpr int QA = 255;       // legacy int32-accumulator quantization
constexpr int ACC_MAX = QA * QA;
constexpr int QA16 = 181;     // int16-accumulator quantization (181*181 = 32761 <= 32767)
constexpr int ACC16_MAX = QA16 * QA16;
constexpr int RESIDUAL_CLAMP = 50;

struct Accumulator {
    union {
        alignas(64) int32_t v[2][HIDDEN];
        alignas(64) int16_t s[2][HIDDEN];
    };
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
bool absolute();               // true for SMA1/SMa1 (evaluation replaces HCE)
int residual_clamp();          // clamp for SMR/SMr networks
bool small16();                // true when the loaded net uses the int16 accumulator

bool loaded();
bool enabled();
void set_enabled(bool on);

// Accumulator maintenance follows make/unmake only while tracking is on.
void set_tracking(bool on);
bool tracking();

void refresh(Accumulator& acc, const Piece board[64]);
void update(Accumulator& acc, const Piece before[64], const Piece after[64]);
// Single-piece deltas.
void add_piece_acc(Accumulator& acc, Piece p, int sq);
void sub_piece_acc(Accumulator& acc, Piece p, int sq);
// Fused multi-piece delta (one pass over the accumulator). Used by make_move
// and unmake_move (with the signs reversed), so no accumulator snapshot is needed.
void apply_terms(Accumulator& acc, const DeltaTerm* terms, int n);

// Network output in centipawns from the side-to-move's point of view.
int output(const Accumulator& acc, int stm);

} // namespace NNUE
