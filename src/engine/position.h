// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Position representation, attack helpers, keys, make/unmake.
#pragma once
#include "bitboard.h"
#include "nnue.h"
#include <cstring>
#include <string>

struct StateInfo {
    Key key = 0;
    Key pawnKey = 0;
    int castling = 0;
    Square ep = SQ_NONE;
    int halfmove = 0;
    Piece captured = NO_PIECE;
    int checkers = 0; // bitmask of checkers squares
};

constexpr int MAX_HIST_PLY = 2048;

struct Position {
    Bitboard byType[7];
    Bitboard byColor[2];
    Piece board[64];
    Color side;
    int castling;
    Square ep;
    int halfmove;
    int gamePly;
    Key key, pawnKey;
    StateInfo* st;
    StateInfo states[MAX_HIST_PLY];
    int keyHistoryCount; // number of keys in keyHistory
    Key keyHistory[MAX_HIST_PLY];
    Move moveHistory[MAX_HIST_PLY]; // moves played (for repetition / killer context)
    int moveHistoryCount;
    NNUE::Accumulator nnueAcc; // incremental NNUE accumulator (follows make/unmake)

    Bitboard pieces(Color c, PieceType pt) const { return byType[pt] & byColor[c]; }
    Bitboard pieces(Color c) const { return byColor[c]; }
    Bitboard pieces(PieceType pt) const { return byType[pt]; }
    Bitboard occupied() const { return byColor[WHITE] | byColor[BLACK]; }
    Piece piece_on(Square s) const { return board[s]; }
    Square king_sq(Color c) const { return Square(lsb_index(byType[KING] & byColor[c])); }
    int phase() const;
    Bitboard attackers_to(Square s, Bitboard occ) const;
    Bitboard attackers_to(Square s) const;
    bool is_attacked(Square s, Color by) const;
    Bitboard checkers() const { return attackers_to(king_sq(side)) & byColor[~side]; }
    bool in_check() const { return checkers() != 0; }
    // Copy another position and rebase the state pointer onto our own state array.
    void copy_from(const Position& o) {
        long long idx = o.st - o.states;
        std::memcpy(byType, o.byType, sizeof(byType));
        std::memcpy(byColor, o.byColor, sizeof(byColor));
        std::memcpy(board, o.board, sizeof(board));
        side = o.side;
        castling = o.castling;
        ep = o.ep;
        halfmove = o.halfmove;
        gamePly = o.gamePly;
        key = o.key;
        pawnKey = o.pawnKey;
        st = o.st;
        std::memcpy(states, o.states, sizeof(StateInfo) * size_t(idx + 1));
        keyHistoryCount = o.keyHistoryCount;
        std::memcpy(keyHistory, o.keyHistory, sizeof(Key) * size_t(std::min(o.keyHistoryCount, MAX_HIST_PLY)));
        moveHistoryCount = o.moveHistoryCount;
        std::memcpy(moveHistory, o.moveHistory, sizeof(Move) * size_t(std::min(o.moveHistoryCount, MAX_HIST_PLY)));
        std::memcpy(&nnueAcc, &o.nnueAcc, sizeof(nnueAcc));
        st = states + idx;
    }
};

void init_position();
bool set_fen(Position& pos, const char* fen);
inline bool set_fen(Position& pos, const std::string& fen) { return set_fen(pos, fen.c_str()); }
std::string fen_of(const Position& pos);

template <typename F>
void generate_moves(const Position& pos, F&& fn, bool capturesOnly = false);

template <typename F>
void generate_legal_moves(const Position& pos, F&& fn);

bool is_legal(const Position& pos, Move m);

void make_move(Position& pos, Move m, StateInfo* newSt);

// Fully reconstruct position fields from the board + state (defensive; used after unmake too).
inline void rebuild_occupancy(Position& pos) {
    // caller ensures board[] is intact; rebuild piece lists
    pos.byType[0] = 0;
    for (int i = 1; i <= 6; i++) pos.byType[i] = 0;
    pos.byColor[0] = pos.byColor[1] = 0;
    for (int sq = 0; sq < 64; sq++) {
        Piece p = pos.board[sq];
        if (p == NO_PIECE) continue;
        pos.byType[type_of(p)] |= 1ULL << sq;
        pos.byColor[color_of(p)] |= 1ULL << sq;
    }
}

void unmake_move(Position& pos, Move m);

inline void do_move(Position& pos, Move m) {
    pos.st++;
    make_move(pos, m, pos.st);
    if (pos.keyHistoryCount < MAX_HIST_PLY) pos.keyHistory[pos.keyHistoryCount] = pos.st->key;
    pos.keyHistoryCount++;
    if (pos.moveHistoryCount < MAX_HIST_PLY) pos.moveHistory[pos.moveHistoryCount] = m;
    pos.moveHistoryCount++;
}

inline void undo_move(Position& pos, Move m) {
    unmake_move(pos, m);
    pos.keyHistoryCount--;
    pos.moveHistoryCount--;
}

// Move generation (defined in position.cpp)
template <typename F>
void generate_moves(const Position& pos, F&& fn, bool capturesOnly) {
    Color us = pos.side;
    Bitboard occ = pos.occupied();
    Bitboard usBB = pos.byColor[us];
    Bitboard themBB = pos.byColor[~us];
    Bitboard targets = capturesOnly ? themBB : ~usBB;
    const int up = us == WHITE ? 8 : -8;
    const int promoRank = us == WHITE ? 6 : 1;
    const int startRank = us == WHITE ? 1 : 6;

    // Pawns (Sonnet order: push, captures, ep per pawn)
    Bitboard b = pos.pieces(us, PAWN);
    while (b) {
        int from = lsb_index(b);
        pop_lsb(b);
        int to = from + up;
        if (!(occ & (1ULL << to))) {
            if (rank_of(Square(from)) == promoRank) {
                fn(make_move(Square(from), Square(to), MF_PROMO, QUEEN));
                fn(make_move(Square(from), Square(to), MF_PROMO, ROOK));
                fn(make_move(Square(from), Square(to), MF_PROMO, BISHOP));
                fn(make_move(Square(from), Square(to), MF_PROMO, KNIGHT));
            } else if (!capturesOnly) {
                fn(make_move(Square(from), Square(to), MF_QUIET));
                if (rank_of(Square(from)) == startRank) {
                    int to2 = to + up;
                    if (!(occ & (1ULL << to2))) fn(make_move(Square(from), Square(to2), MF_DOUBLE));
                }
            }
        }
        Bitboard att = PawnAtt[us][from] & themBB;
        while (att) {
            int t = lsb_index(att);
            pop_lsb(att);
            if (rank_of(Square(from)) == promoRank) {
                fn(make_move(Square(from), Square(t), MF_PROMO_CAP, QUEEN));
                fn(make_move(Square(from), Square(t), MF_PROMO_CAP, ROOK));
                fn(make_move(Square(from), Square(t), MF_PROMO_CAP, BISHOP));
                fn(make_move(Square(from), Square(t), MF_PROMO_CAP, KNIGHT));
            } else {
                fn(make_move(Square(from), Square(t), MF_CAPTURE));
            }
        }
        if (pos.ep != SQ_NONE && (PawnAtt[us][from] & (1ULL << int(pos.ep))))
            fn(make_move(Square(from), pos.ep, MF_EP));
    }
    // Knights
    b = pos.pieces(us, KNIGHT);
    while (b) {
        int from = lsb_index(b);
        pop_lsb(b);
        Bitboard att = KnightAtt[from] & targets;
        while (att) {
            int to = lsb_index(att);
            pop_lsb(att);
            fn(make_move(Square(from), Square(to), (themBB & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
        }
    }
    // Bishops
    b = pos.pieces(us, BISHOP);
    while (b) {
        int from = lsb_index(b);
        pop_lsb(b);
        Bitboard att = bishop_attacks(Square(from), occ) & targets;
        while (att) {
            int to = lsb_index(att);
            pop_lsb(att);
            fn(make_move(Square(from), Square(to), (themBB & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
        }
    }
    // Rooks
    b = pos.pieces(us, ROOK);
    while (b) {
        int from = lsb_index(b);
        pop_lsb(b);
        Bitboard att = rook_attacks(Square(from), occ) & targets;
        while (att) {
            int to = lsb_index(att);
            pop_lsb(att);
            fn(make_move(Square(from), Square(to), (themBB & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
        }
    }
    // Queens
    b = pos.pieces(us, QUEEN);
    while (b) {
        int from = lsb_index(b);
        pop_lsb(b);
        Bitboard att = queen_attacks(Square(from), occ) & targets;
        while (att) {
            int to = lsb_index(att);
            pop_lsb(att);
            fn(make_move(Square(from), Square(to), (themBB & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
        }
    }
    // King + castling (Sonnet checks with current occupancy, no rook-presence test)
    {
        Square ksq = pos.king_sq(us);
        Bitboard att = KingAtt[ksq] & targets;
        while (att) {
            int to = lsb_index(att);
            pop_lsb(att);
            fn(make_move(ksq, Square(to), (themBB & (1ULL << to)) ? MF_CAPTURE : MF_QUIET));
        }
        if (!capturesOnly) {
            int cr = pos.castling;
            int o = us == WHITE ? 0 : 56;
            Bitboard theirPieces = pos.byColor[~us];
            if (cr & (us == WHITE ? WK : BK)) {
                if (!(occ & ((1ULL << (o + 5)) | (1ULL << (o + 6)))) &&
                    !(pos.attackers_to(Square(o + 4), occ) & theirPieces) &&
                    !(pos.attackers_to(Square(o + 5), occ) & theirPieces) &&
                    !(pos.attackers_to(Square(o + 6), occ) & theirPieces))
                    fn(make_move(Square(o + 4), Square(o + 6), MF_KCASTLE));
            }
            if (cr & (us == WHITE ? WQ : BQ)) {
                if (!(occ & ((1ULL << (o + 1)) | (1ULL << (o + 2)) | (1ULL << (o + 3)))) &&
                    !(pos.attackers_to(Square(o + 4), occ) & theirPieces) &&
                    !(pos.attackers_to(Square(o + 3), occ) & theirPieces) &&
                    !(pos.attackers_to(Square(o + 2), occ) & theirPieces))
                    fn(make_move(Square(o + 4), Square(o + 2), MF_QCASTLE));
            }
        }
    }
}

template <typename F>
void generate_legal_moves(const Position& pos, F&& fn) {
    generate_moves(pos, [&](Move m) {
        if (is_legal(pos, m)) fn(m);
    });
}
