// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Static exchange evaluation (classic swap algorithm with x-ray updates).
#include "see.h"
#include <algorithm>

namespace {
const int Val[7] = {0, 100, 320, 330, 500, 900, 20000};
}

int see(const Position& pos, Move m) {
    Square from = from_sq(m), to = to_sq(m);
    int flag = move_flag(m);
    Bitboard occ = pos.occupied();
    Bitboard occupied = occ ^ (1ULL << from); // from square now empty; target square updated below
    if (flag == MF_EP) occupied ^= 1ULL << (int(to) + (pos.side == WHITE ? -8 : 8));
    // For a normal capture the captured piece is removed from 'to' but our piece is placed there;
    // occupancy of 'to' stays set (the capturing piece). For a quiet move it becomes set.
    occupied |= 1ULL << to;

    int gain[32];
    int d = 0;
    int capturedVal = 0;
    if (flag == MF_EP) capturedVal = Val[PAWN];
    else if (flag == MF_CAPTURE || flag == MF_PROMO_CAP) capturedVal = Val[type_of(pos.board[to])];
    PieceType attacker = type_of(pos.board[from]);
    if (flag == MF_PROMO || flag == MF_PROMO_CAP) {
        attacker = promo_type(m);
        capturedVal += Val[attacker] - Val[PAWN];
    }
    gain[0] = capturedVal;

    Bitboard attackers = pos.attackers_to(to, occupied) & occupied;
    Color stm = ~pos.side;
    // The piece that just moved onto 'to' must be removed from its original square (done via occupied)
    // but it still appears as a defender of 'to'? It sits on 'to' and is owned by ~stm, not stm.
    for (;;) {
        Bitboard att = attackers & pos.byColor[stm] & occupied;
        if (!att) break;
        PieceType pt = NO_TYPE;
        for (int t = PAWN; t <= KING; t++) {
            if (att & pos.pieces(stm, PieceType(t))) { pt = PieceType(t); break; }
        }
        if (pt == NO_TYPE) break;
        d++;
        if (d >= 31) break;
        gain[d] = Val[attacker] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) { d--; break; }
        attacker = pt;
        // choose the least valuable attacker
        Bitboard attBB = att & pos.pieces(stm, pt);
        Square sq = Square(lsb_index(attBB));
        occupied ^= 1ULL << sq;
        attackers = pos.attackers_to(to, occupied) & occupied;
        stm = ~stm;
    }
    while (d > 0) {
        gain[d - 1] = std::max(-gain[d - 1], gain[d]);
        gain[d - 1] = -gain[d - 1];
        d--;
        // Standard: gain[d-1] = -max(-gain[d-1], gain[d])  == min(gain[d-1], -gain[d])
    }
    return gain[0];
}

bool see_ge(const Position& pos, Move m, int threshold) {
    return see(pos, m) >= threshold;
}
