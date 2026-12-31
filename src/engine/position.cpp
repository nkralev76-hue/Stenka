// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Position: keys, FEN, attacks, legality, make/unmake.
#include "position.h"
#include <cctype>
#include <cstring>
#include <sstream>

Key ZobPiece[16][64], ZobCastling[16], ZobSide, ZobEp[8];

namespace {
uint64_t zrng_state = 0x123456789ABCDEF0ULL;
uint64_t zrng() {
    uint64_t z = (zrng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
} // namespace

void init_position() {
    zrng_state = 0x123456789ABCDEF0ULL;
    for (int p = 0; p < 16; p++)
        for (int s = 0; s < 64; s++) ZobPiece[p][s] = zrng();
    for (int i = 0; i < 16; i++) ZobCastling[i] = zrng();
    for (int i = 0; i < 8; i++) ZobEp[i] = zrng();
    ZobSide = zrng();
}

int Position::phase() const {
    int p = 4 * (popcount(byType[KNIGHT]) + popcount(byType[BISHOP])) + 2 * popcount(byType[ROOK]) + 4 * popcount(byType[QUEEN]);
    return p > 24 ? 24 : p;
}

Bitboard Position::attackers_to(Square s, Bitboard occ) const {
    return (PawnAtt[BLACK][s] & pieces(WHITE, PAWN)) | (PawnAtt[WHITE][s] & pieces(BLACK, PAWN)) |
           (KnightAtt[s] & byType[KNIGHT]) | (KingAtt[s] & byType[KING]) |
           (bishop_attacks(s, occ) & (byType[BISHOP] | byType[QUEEN])) |
           (rook_attacks(s, occ) & (byType[ROOK] | byType[QUEEN]));
}
Bitboard Position::attackers_to(Square s) const { return attackers_to(s, occupied()); }

bool Position::is_attacked(Square s, Color by) const {
    return (PawnAtt[~by][s] & pieces(by, PAWN)) || (KnightAtt[s] & pieces(by, KNIGHT)) ||
           (KingAtt[s] & pieces(by, KING)) ||
           ((bishop_attacks(s, occupied()) & (pieces(by, BISHOP) | pieces(by, QUEEN))) != 0) ||
           ((rook_attacks(s, occupied()) & (pieces(by, ROOK) | pieces(by, QUEEN))) != 0);
}

namespace {
Key compute_key(const Position& pos) {
    Key k = 0;
    for (Square s = SQ_A1; s <= SQ_H8; s++)
        if (pos.board[s] != NO_PIECE) k ^= ZobPiece[pos.board[s]][s];
    k ^= ZobCastling[pos.castling];
    if (pos.ep != SQ_NONE) k ^= ZobEp[file_of(pos.ep)];
    if (pos.side == BLACK) k ^= ZobSide;
    return k;
}
Key compute_pawn_key(const Position& pos) {
    Key k = 0;
    Bitboard b = pos.byType[PAWN];
    while (b) {
        int s = lsb_index(b);
        pop_lsb(b);
        k ^= ZobPiece[pos.board[s]][s];
    }
    return k;
}
void put_piece(Position& pos, Piece p, Square s) {
    pos.board[s] = p;
    pos.byType[type_of(p)] |= 1ULL << s;
    pos.byColor[color_of(p)] |= 1ULL << s;
}
void remove_piece(Position& pos, Square s) {
    Piece p = pos.board[s];
    pos.board[s] = NO_PIECE;
    pos.byType[type_of(p)] ^= 1ULL << s;
    pos.byColor[color_of(p)] ^= 1ULL << s;
}
} // namespace

bool set_fen(Position& pos, const char* fen) {
    while (*fen == ' ') fen++;
    for (int z = 0; z < 7; z++) pos.byType[z] = 0;
    pos.byColor[WHITE] = pos.byColor[BLACK] = 0;
    for (int z = 0; z < 64; z++) pos.board[z] = NO_PIECE;
    // board part
    int r = 7, f = 0;
    const char* p = fen;
    while (*p && *p != ' ') {
        char ch = *p++;
        if (ch == '/') { r--; f = 0; continue; }
        if (ch >= 49 && ch <= 56) { f += ch - 48; continue; }
        Color c = (ch >= 'A' && ch <= 'Z') ? WHITE : BLACK;
        char lc = (char)(ch | 32);
        PieceType pt = lc == 'p' ? PAWN : lc == 'n' ? KNIGHT : lc == 'b' ? BISHOP : lc == 'r' ? ROOK : lc == 'q' ? QUEEN : KING;
        if (r >= 0 && r < 8 && f >= 0 && f < 8) {
            Piece pc = make_piece(c, pt);
            Square sq = make_sq(f, r);
            pos.board[sq] = pc;
            pos.byType[int(pt)] |= 1ULL << sq;
            pos.byColor[int(c)] |= 1ULL << sq;
        }
        f++;
    }
    while (*p == ' ') p++;
    pos.side = (*p == 'b') ? BLACK : WHITE;
    while (*p && *p != ' ') p++;
    while (*p == ' ') p++;
    pos.castling = 0;
    const char* cs = p;
    while (*p && *p != ' ') p++;
    for (const char* q = cs; q < p; q++) {
        if (*q == 'K') pos.castling |= WK;
        else if (*q == 'Q') pos.castling |= WQ;
        else if (*q == 'k') pos.castling |= BK;
        else if (*q == 'q') pos.castling |= BQ;
    }
    while (*p == ' ') p++;
    pos.ep = SQ_NONE;
    if (*p && *p != '-') pos.ep = make_sq(p[0] - 'a', p[1] - '1');
    while (*p && *p != ' ') p++;
    while (*p == ' ') p++;
    int hm = 0, fm = 1;
    while (*p >= 48 && *p <= 57) { hm = hm * 10 + (*p - 48); p++; }
    while (*p == ' ') p++;
    { int v = 0, cnt = 0; while (*p >= 48 && *p <= 57) { v = v * 10 + (*p - 48); p++; cnt++; } if (cnt) fm = v; }


    // A position without both kings is not playable and would crash move generation.
    if (!(pos.byType[KING] & pos.byColor[WHITE]) || !(pos.byType[KING] & pos.byColor[BLACK]))
        return false;

    // remove impossible castling rights
    if (pos.board[SQ_E1] != W_KING) pos.castling &= ~(WK | WQ);
    if (pos.board[SQ_H1] != W_ROOK) pos.castling &= ~WK;
    if (pos.board[SQ_A1] != W_ROOK) pos.castling &= ~WQ;
    if (pos.board[SQ_E8] != Piece(W_KING + 8)) pos.castling &= ~(BK | BQ);
    if (pos.board[SQ_H8] != Piece(W_ROOK + 8)) pos.castling &= ~BK;
    if (pos.board[SQ_A8] != Piece(W_ROOK + 8)) pos.castling &= ~BQ;
    pos.halfmove = hm;
    pos.gamePly = (fm - 1) * 2 + (pos.side == BLACK);
    if (pos.ep != SQ_NONE) {
        bool ok = (PawnAtt[~pos.side][pos.ep] & pos.pieces(pos.side, PAWN)) != 0;
        if (!ok) pos.ep = SQ_NONE;
    }
    pos.st = &pos.states[0];
    pos.st->castling = pos.castling;
    pos.st->ep = pos.ep;
    pos.st->halfmove = pos.halfmove;
    pos.st->captured = NO_PIECE;
    pos.st->pawnKey = compute_pawn_key(pos);
    pos.st->key = compute_key(pos);    pos.st->checkers = 0;
    pos.pawnKey = pos.st->pawnKey;
    pos.key = pos.st->key;
    pos.keyHistoryCount = 0;
    pos.keyHistory[pos.keyHistoryCount++] = pos.key;
    pos.moveHistoryCount = 0;
    pos.st->checkers = int(pos.checkers());
    NNUE::refresh(pos.nnueAcc, pos.board);
    return true;
}

std::string fen_of(const Position& pos) {
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            Piece p = pos.board[make_sq(f, r)];
            if (p == NO_PIECE) { empty++; continue; }
            if (empty) { s += char('0' + empty); empty = 0; }
            char ch = type_of(p) == PAWN ? 'p' : type_of(p) == KNIGHT ? 'n' : type_of(p) == BISHOP ? 'b' : type_of(p) == ROOK ? 'r' : type_of(p) == QUEEN ? 'q' : 'k';
            s += color_of(p) == WHITE ? (char)toupper((unsigned char)ch) : ch;
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += pos.side == WHITE ? " w " : " b ";
    std::string cs;
    if (pos.castling & WK) cs += 'K';
    if (pos.castling & WQ) cs += 'Q';
    if (pos.castling & BK) cs += 'k';
    if (pos.castling & BQ) cs += 'q';
    if (cs.empty()) cs = "-";
    s += cs + " ";
    if (pos.ep == SQ_NONE) s += "-";
    else { s += char('a' + file_of(pos.ep)); s += char('1' + rank_of(pos.ep)); }
    s += " " + std::to_string(pos.halfmove) + " " + std::to_string(pos.gamePly / 2 + 1);
    return s;
}

bool is_legal(const Position& pos, Move m) {
    Color us = pos.side;
    Square ksq = pos.king_sq(us);
    Square from = from_sq(m), to = to_sq(m);
    int flag = move_flag(m);
    Bitboard occ = pos.occupied();
    Bitboard them = pos.byColor[~us];

    // occupancy after the move: the piece leaves 'from', 'to' is occupied (captured piece or not)
    Bitboard occAfter = (occ ^ (1ULL << from)) | (1ULL << to);
    if (flag == MF_EP) occAfter ^= 1ULL << (int(to) + (us == WHITE ? -8 : 8));
    Square newKing = from == ksq ? to : ksq;
    // castling: king path
    if (flag == MF_KCASTLE) {
        int r = rank_of(ksq);
        Square f1 = make_sq(5, r), g1 = make_sq(6, r);
        Bitboard occNoK = occ ^ (1ULL << ksq);
        return !(pos.attackers_to(f1, occNoK) & them) && !(pos.attackers_to(g1, occNoK) & them);
    }
    if (flag == MF_QCASTLE) {
        int r = rank_of(ksq);
        Square d1 = make_sq(3, r), c1 = make_sq(2, r);
        Bitboard occNoK = occ ^ (1ULL << ksq);
        return !(pos.attackers_to(d1, occNoK) & them) && !(pos.attackers_to(c1, occNoK ^ (1ULL << d1)) & them);
    }
    // Attackers at the king's new square after the move. The attack computation uses the
    // current piece bitboards, so the captured piece must be masked out explicitly
    // (otherwise a captured checker still shows up as an attacker).
    Bitboard att = pos.attackers_to(newKing, occAfter) & them;
    if (flag == MF_CAPTURE || flag == MF_PROMO_CAP) att &= ~(1ULL << to);
    if (flag == MF_EP) att &= ~(1ULL << (int(to) + (us == WHITE ? -8 : 8)));
    return att == 0;
}

void make_move(Position& pos, Move m, StateInfo* newSt) {
    Color us = pos.side, them = ~us;
    Square from = from_sq(m), to = to_sq(m);
    int flag = move_flag(m);
    Piece pc = pos.board[from];
    const bool nnueTrack = NNUE::tracking();
    NNUE::DeltaTerm nt[6];
    int nn = 0;

    Key k = pos.key ^ ZobSide;

    // remove old ep from key
    if (pos.ep != SQ_NONE) k ^= ZobEp[file_of(pos.ep)];
    newSt->ep = SQ_NONE;
    newSt->castling = pos.castling;
    newSt->halfmove = pos.halfmove + 1;

    // The captured piece (if any) is whatever stood on the destination square before the move
    // (for en passant: the enemy pawn behind the destination). The move flag is not trusted
    // for this decision.
    Piece captured = NO_PIECE;
    Square capSq = to;
    if (flag == MF_EP) {
        capSq = Square(int(to) + (us == WHITE ? -8 : 8));
        captured = pos.board[capSq];
    } else if (flag == MF_KCASTLE || flag == MF_QCASTLE) {
        captured = NO_PIECE;
    } else {
        captured = pos.board[to];
    }
    newSt->captured = captured;
    if (captured != NO_PIECE) newSt->halfmove = 0;
    Key pk = pos.pawnKey;
    if (captured != NO_PIECE && flag == MF_EP) {
        k ^= ZobPiece[captured][capSq];
        if (type_of(captured) == PAWN) pk ^= ZobPiece[captured][capSq];
        newSt->halfmove = 0;
        pos.board[capSq] = NO_PIECE;
        Bitboard capBit = 1ULL << int(capSq);
        pos.byColor[~us] &= ~capBit;
        pos.byType[type_of(captured)] &= ~capBit;
    }

    PieceType ptype = type_of(pc);
    // remove the moving piece from its origin (its origin square is still occupied in the lists)
    remove_piece(pos, from);
    k ^= ZobPiece[pc][from];
    if (ptype == PAWN) pk ^= ZobPiece[pc][from];
    // a normal capture: overwrite 'to' in the lists (the captured piece was still listed there)
    if (captured != NO_PIECE && flag != MF_EP) {
        Bitboard bit = 1ULL << capSq;
        pos.byColor[~us] &= ~bit;
        pos.byType[type_of(captured)] &= ~bit;
        k ^= ZobPiece[captured][capSq];
        if (type_of(captured) == PAWN) pk ^= ZobPiece[captured][capSq];
    }

    Piece placed = pc;
    if (flag == MF_PROMO || flag == MF_PROMO_CAP) {
        placed = make_piece(us, promo_type(m));
        // Zobrist: the pawn leaving from square was already handled above with ZobPiece[pc][from]
    }
    put_piece(pos, placed, to);
    k ^= ZobPiece[placed][to];
    if (ptype == PAWN) {
        // On promotion the pawn disappears from 'to', so pawnKey must not include
        // any piece there (only the removal from 'from' above applies).
        if (flag != MF_PROMO && flag != MF_PROMO_CAP) pk ^= ZobPiece[pc][to];
        newSt->halfmove = 0;
    }

    if (flag == MF_KCASTLE) {
        Square rf = us == WHITE ? SQ_H1 : SQ_H8, rt = us == WHITE ? SQ_F1 : SQ_F8;
        Piece rook = pos.board[rf];
        remove_piece(pos, rf);
        put_piece(pos, rook, rt);
        if (nnueTrack) { nt[nn++] = {rook, rf, -1}; nt[nn++] = {rook, rt, +1}; }
        k ^= ZobPiece[rook][rf] ^ ZobPiece[rook][rt];
    } else if (flag == MF_QCASTLE) {
        Square rf = us == WHITE ? SQ_A1 : SQ_A8, rt = us == WHITE ? SQ_D1 : SQ_D8;
        Piece rook = pos.board[rf];
        remove_piece(pos, rf);
        put_piece(pos, rook, rt);
        if (nnueTrack) { nt[nn++] = {rook, rf, -1}; nt[nn++] = {rook, rt, +1}; }
        k ^= ZobPiece[rook][rf] ^ ZobPiece[rook][rt];
    } else if (flag == MF_DOUBLE) {
        Square eps = Square(int(from) + (us == WHITE ? 8 : -8));
        // only if an enemy pawn can pseudo-capture it
        if (PawnAtt[us][eps] & pos.pieces(them, PAWN)) {
            newSt->ep = eps;
            k ^= ZobEp[file_of(eps)];
        }
    }

    int newCr = pos.castling;
    if (from == SQ_A1 || to == SQ_A1) newCr &= ~WQ;
    if (from == SQ_H1 || to == SQ_H1) newCr &= ~WK;
    if (from == SQ_A8 || to == SQ_A8) newCr &= ~BQ;
    if (from == SQ_H8 || to == SQ_H8) newCr &= ~BK;
    if (from == SQ_E1 || to == SQ_E1) newCr &= ~(WK | WQ);
    if (from == SQ_E8 || to == SQ_E8) newCr &= ~(BK | BQ);
    if (newCr != pos.castling) {
        k ^= ZobCastling[pos.castling] ^ ZobCastling[newCr];
        pos.castling = newCr;
    }
    newSt->castling = newCr;
    pos.ep = newSt->ep;
    pos.halfmove = newSt->halfmove;
    pos.key = k;
    pos.pawnKey = pk;
    newSt->key = k;
    newSt->pawnKey = pk;
    pos.gamePly++;
    pos.side = them;
    if (nnueTrack) {
        // Base terms: moving piece leaves 'from', captured piece (if any) leaves
        // 'capSq', the (possibly promoted) piece appears on 'to'. For castling the
        // rook terms were appended above, so everything is applied in one pass.
        nt[nn++] = {pc, from, -1};
        if (captured != NO_PIECE) nt[nn++] = {captured, capSq, -1};
        nt[nn++] = {placed, to, +1};
        NNUE::apply_terms(pos.nnueAcc, nt, nn);
        // A king move may change the perspective's king bucket (or the king
        // itself is a feature), so rebuild that perspective from the board.
        if (ptype == KING) NNUE::on_king_move(pos.nnueAcc, pos.board, int(us));
    }
}

void unmake_move(Position& pos, Move m) {
    Color us = ~pos.side; // the side that made the move
    pos.side = us;
    Square from = from_sq(m), to = to_sq(m);
    int flag = move_flag(m);
    StateInfo* st = pos.st;
    StateInfo* prev = pos.st - 1;
    const bool nnueTrack = NNUE::tracking();
    NNUE::DeltaTerm nt[6];
    int nn = 0;

    Piece placed = pos.board[to];
    Piece pc = placed;
    if (flag == MF_PROMO || flag == MF_PROMO_CAP) pc = make_piece(us, PAWN);
    if (nnueTrack) { nt[nn++] = {placed, to, -1}; nt[nn++] = {pc, from, +1}; }
    // remove the moving piece from 'to'
    remove_piece(pos, to);
    put_piece(pos, pc, from);
    // restore the captured material (or the pawn captured en passant)
    if (flag == MF_EP) {
        Square capSq = Square(int(to) + (us == WHITE ? -8 : 8));
        Piece capPawn = make_piece(~us, PAWN);
        if (nnueTrack) nt[nn++] = {capPawn, capSq, +1};
        put_piece(pos, capPawn, capSq);
    } else if (flag == MF_CAPTURE || flag == MF_PROMO_CAP) {
        if (nnueTrack) nt[nn++] = {st->captured, to, +1};
        put_piece(pos, st->captured, to);
    }
    if (flag == MF_KCASTLE) {
        Square rf = us == WHITE ? SQ_H1 : SQ_H8, rt = us == WHITE ? SQ_F1 : SQ_F8;
        Piece rook = pos.board[rt];
        if (nnueTrack) { nt[nn++] = {rook, rt, -1}; nt[nn++] = {rook, rf, +1}; }
        remove_piece(pos, rt);
        put_piece(pos, rook, rf);
    } else if (flag == MF_QCASTLE) {
        Square rf = us == WHITE ? SQ_A1 : SQ_A8, rt = us == WHITE ? SQ_D1 : SQ_D8;
        Piece rook = pos.board[rt];
        if (nnueTrack) { nt[nn++] = {rook, rt, -1}; nt[nn++] = {rook, rf, +1}; }
        remove_piece(pos, rt);
        put_piece(pos, rook, rf);
    }
    pos.castling = prev->castling;
    pos.ep = prev->ep;
    pos.halfmove = prev->halfmove;
    pos.gamePly--;
    pos.key = prev->key;
    pos.pawnKey = prev->pawnKey;
    pos.st = prev;
    if (nnueTrack) {
        NNUE::apply_terms(pos.nnueAcc, nt, nn);
        if (type_of(pc) == KING) NNUE::on_king_move(pos.nnueAcc, pos.board, int(us));
    }
}