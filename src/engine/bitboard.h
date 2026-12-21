// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Bitboard types and helpers for Stenka.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <vector>

using Bitboard = uint64_t;
using Key = uint64_t;

inline int popcount(Bitboard b) { return __builtin_popcountll(b); }
inline int lsb_index(Bitboard b) { return __builtin_ctzll(b); }
inline int msb_index(Bitboard b) { return 63 - __builtin_clzll(b); }
inline Bitboard lsb_bb(Bitboard b) { return b & -b; }
inline void pop_lsb(Bitboard& b) { b &= b - 1; }

enum Color : int { WHITE, BLACK };
enum PieceType : int { NO_TYPE, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NT };
enum Piece : int { NO_PIECE, W_PAWN = 1, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING };

constexpr Color operator~(Color c) { return Color(c ^ BLACK); }
constexpr Piece make_piece(Color c, PieceType pt) { return Piece(pt + (c << 3)); }
constexpr PieceType type_of(Piece p) { return PieceType(p & 7); }
constexpr Color color_of(Piece p) { return Color(p >> 3); }

enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64
};

constexpr Square& operator++(Square& s) { s = Square(int(s) + 1); return s; }
inline Square operator++(Square& s, int) { Square tmp = s; s = Square(int(s) + 1); return tmp; }
inline Square operator+(Square s, int i) { return Square(int(s) + i); }

constexpr int file_of(Square s) { return s & 7; }
constexpr int rank_of(Square s) { return s >> 3; }
constexpr int relative_rank(Color c, int r) { return c == WHITE ? r : 7 - r; }
constexpr int relative_sq(Color c, int s) { return c == WHITE ? s : s ^ 56; }
constexpr Square make_sq(int f, int r) { return Square((r << 3) | f); }

enum Castling : int { NO_CASTLING, WK = 1, WQ = 2, BK = 4, BQ = 8, ALL_CASTLING = 15 };
enum MoveFlag : int { MF_QUIET = 0, MF_DOUBLE = 1, MF_KCASTLE = 2, MF_QCASTLE = 3, MF_CAPTURE = 4, MF_EP = 5, MF_PROMO = 6, MF_PROMO_CAP = 7 };

// Move encoding: from(6) | to(6) | promotion piece(2: N..Q) | flag(3+ bits in a 32-bit word)
using Move = uint32_t;
constexpr Move MOVE_NONE = 0;

constexpr Move make_move(Square from, Square to, int flag = 0, PieceType promo = NO_TYPE) {
    int p = promo == NO_TYPE ? 0 : (int(promo) - 2);
    return Move(from | (to << 6) | (p << 12) | (flag << 14));
}
constexpr Square from_sq(Move m) { return Square(m & 63); }
constexpr Square to_sq(Move m) { return Square((m >> 6) & 63); }
constexpr int move_flag(Move m) { return m >> 14; }
constexpr PieceType promo_type(Move m) { return PieceType(((m >> 12) & 3) + 2); }
constexpr bool is_capture(Move m) { return move_flag(m) >= MF_CAPTURE; }
constexpr bool is_promo(Move m) { return move_flag(m) >= MF_PROMO; }
constexpr bool is_ep(Move m) { return move_flag(m) == MF_EP; }

inline Bitboard shift_n(Bitboard b) { return b << 8; }
inline Bitboard shift_s(Bitboard b) { return b >> 8; }
inline Bitboard shift_ne(Bitboard b) { return (b & ~0x8080808080808080ULL) << 9; }
inline Bitboard shift_nw(Bitboard b) { return (b & ~0x0101010101010101ULL) << 7; }
inline Bitboard shift_se(Bitboard b) { return (b >> 7) & ~0x0101010101010101ULL; }
inline Bitboard shift_sw(Bitboard b) { return (b >> 9) & ~0x8080808080808080ULL; }

inline Bitboard pawn_attacks(Color c, Bitboard pawns) {
    return c == WHITE ? shift_ne(pawns) | shift_nw(pawns) : shift_se(pawns) | shift_sw(pawns);
}

extern Bitboard KnightAtt[64], KingAtt[64], PawnAtt[2][64], Between[64][64], LineBB[64][64];
extern Bitboard FileBB[8], AdjFilesBB[8], RankBB[8], PassedMask[2][64];

struct MagicEntry {
    Bitboard mask = 0, magic = 0;
    const Bitboard* att = nullptr;
    int shift = 0;
};
extern MagicEntry RookMagics[64], BishopMagics[64];

inline Bitboard rook_attacks(Square s, Bitboard occ) {
    const MagicEntry& mg = RookMagics[s];
    return mg.att[((occ & mg.mask) * mg.magic) >> mg.shift];
}
inline Bitboard bishop_attacks(Square s, Bitboard occ) {
    const MagicEntry& mg = BishopMagics[s];
    return mg.att[((occ & mg.mask) * mg.magic) >> mg.shift];
}
inline Bitboard queen_attacks(Square s, Bitboard occ) { return rook_attacks(s, occ) | bishop_attacks(s, occ); }
inline Bitboard between_bb(Square a, Square b) { return Between[a][b]; }
inline Bitboard line_bb(Square a, Square b) { return LineBB[a][b]; }

inline Bitboard attacks_bb(PieceType pt, Square s, Bitboard occ) {
    switch (pt) {
        case KNIGHT: return KnightAtt[s];
        case BISHOP: return bishop_attacks(s, occ);
        case ROOK: return rook_attacks(s, occ);
        case QUEEN: return queen_attacks(s, occ);
        case KING: return KingAtt[s];
        default: return 0;
    }
}

void init_bitboards();
