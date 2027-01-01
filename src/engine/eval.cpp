// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Hand-crafted evaluation (HCE) for Stenka.
// PeSTO-style tapered eval with Sonnet 5.5 tables and tuned parameters.
#include "eval.h"
#include "nnue.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace Eval {

const int MgValue[7] = {0, 82, 337, 365, 477, 1025, 0};
const int EgValue[7] = {0, 94, 281, 297, 512, 936, 0};
const int PieceValue[7] = {0, 100, 320, 330, 500, 900, 0};
static const int MGV[6] = {82, 337, 365, 477, 1025, 0};
static const int EGV[6] = {94, 281, 297, 512, 936, 0};

// Sonnet 5.5 tables (a8 first, as in sonnet55_s5.cpp)
static const int mgT[6][64] = {
{0, 0, 0, 0, 0, 0, 0, 0, 97, 133, 61, 94, 68, 125, 34, -12, -1, 5, 26, 31, 64, 56, 25, -22, -10, 14, 2, 25, 23, 11, 10, -25, -22, -1, -2, 13, 14, 12, 9, -26, -23, -4, -6, -9, -2, 5, 23, -12, -32, 2, -18, -16, -11, 22, 41, -16, 0, 0, 0, 0, 0, 0, 0, 0},
{-167, -89, -34, -49, 61, -97, -15, -107, -72, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65, 85, 129, 73, 44, -8, 20, 20, 52, 37, 70, 21, 23, -12, 3, 14, 16, 28, 22, 21, -5, -22, -7, 10, 10, 19, 13, 29, -17, -29, -53, -10, -4, 1, 16, -15, -19, -105, -17, -58, -33, -17, -28, -16, -22},
{-29, 4, -82, -37, -25, -42, 7, -8, -25, 15, -18, -13, 30, 59, 17, -47, -14, 39, 43, 40, 35, 50, 37, -1, -5, 8, 19, 49, 36, 35, 7, 0, -7, 15, 14, 27, 31, 8, 11, 4, 2, 15, 11, 13, 8, 25, 16, 11, 3, 12, 14, 0, 8, 22, 34, 0, -33, -3, -10, -20, -14, -12, -39, -20},
{32, 42, 32, 51, 63, 9, 31, 43, 25, 31, 57, 62, 80, 67, 26, 44, -4, 19, 25, 38, 18, 46, 61, 16, -23, -11, 9, 26, 24, 35, -8, -21, -35, -26, -12, -1, 8, -6, 5, -23, -43, -25, -16, -17, 3, -1, -6, -35, -39, -15, -20, -8, -3, 10, -4, -71, -18, -14, 1, 12, 15, 4, -45, -17},
{-28, 0, 29, 12, 59, 44, 43, 44, -22, -38, -5, 1, -16, 57, 27, 54, -12, -17, 8, 8, 30, 56, 47, 55, -26, -26, -15, -16, -1, 16, -3, 3, -4, -26, -10, -11, -1, -4, 2, -1, -14, 2, -11, -6, -9, 5, 14, 4, -35, -8, 9, 5, 6, 15, -3, 1, -2, -18, -9, 8, -14, -25, -31, -50},
{-65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20, 6, 22, -22, -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51, -14, -14, -22, -45, -44, -30, -15, -27, 1, 5, -9, -65, -42, -18, 8, 11, -15, 32, 12, -54, 4, -28, 34, 18}
};
static const int egT[6][64] = {
{0, 0, 0, 0, 0, 0, 0, 0, 171, 170, 157, 131, 146, 130, 164, 182, 96, 93, 84, 63, 52, 49, 81, 81, 39, 25, 12, 4, -5, 2, 10, 16, 16, 12, -4, -3, -10, -8, 2, 2, 8, 10, -2, 7, 5, -1, -4, -7, 15, 7, 14, 14, 12, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0},
{-58, -38, -13, -28, -31, -27, -63, -99, -24, -8, -25, -2, -9, -25, -25, -52, -24, -20, 10, 9, 0, -10, -19, -41, -17, 6, 22, 22, 23, 10, 10, -18, -19, -7, 15, 26, 18, 16, 4, -18, -24, -5, 4, 13, 8, -3, -19, -22, -42, -20, -10, -6, -2, -22, -24, -44, -29, -52, -23, -15, -22, -19, -51, -64},
{-14, -21, -10, -8, -6, -9, -17, -24, -7, -4, 7, -11, -4, -13, -4, -13, 4, -6, 1, -2, -2, 7, 0, 4, -4, 11, 12, 10, 14, 8, 3, 3, -6, 3, 14, 15, 5, 9, -1, -9, -12, -3, 4, 10, 14, 6, -7, -13, -15, -21, -9, -1, 6, -9, -11, -27, -22, -9, -22, -5, -9, -12, -5, -17},
{12, 10, 18, 15, 11, 12, 8, 7, 11, 11, 11, 9, -2, 2, 7, 4, 9, 7, 7, 7, 6, 0, -5, -2, 5, 4, 13, 2, 3, 1, 0, 3, 5, 5, 8, 4, -5, -4, -8, -10, -4, 0, -5, -1, -8, -13, -8, -16, -7, -6, 1, 2, -11, -9, -11, -3, -7, 2, -1, -2, -10, -13, 4, -21},
{-9, 22, 22, 27, 26, 19, 10, 20, -16, 21, 32, 41, 58, 25, 30, 0, -19, 6, 9, 49, 48, 35, 19, 8, 3, 23, 24, 45, 57, 40, 57, 36, -17, 28, 18, 47, 31, 34, 38, 23, -16, -27, 16, 6, 8, 17, 10, 5, -22, -23, -31, -15, -17, -24, -36, -32, -33, -28, -22, -44, -5, -32, -20, -41},
{-75, -35, -18, -18, -11, 15, 4, -18, -12, 17, 13, 16, 16, 36, 23, 11, 10, 17, 22, 15, 19, 45, 43, 13, -8, 22, 24, 26, 27, 34, 26, 2, -18, -4, 20, 23, 26, 23, 9, -11, -20, -4, 11, 21, 22, 17, 9, -9, -27, -10, 4, 14, 15, 9, -3, -13, -53, -35, -19, -10, -28, -14, -28, -43}
};

// Tunable evaluation parameters (Sonnet 5.5 tuned values), index 0 = mg, 1 = eg
static int PASS_MG[8] = {0, 0, -1, 9, 13, 34, 37, 0};
static int PASS_EG[8] = {0, 0, 22, 38, 57, 52, 48, 0};
static int P_NMOB[2] = {4, 0}, P_BMOB[2] = {4, 4}, P_RMOB[2] = {3, 3}, P_QMOB[2] = {3, -7};
static int P_OUTPOST[2] = {26, 11}, P_BPAIR[2] = {39, 47}, P_ROPEN[2] = {38, 1}, P_RSEMI[2] = {12, 25}, P_R7[2] = {1, 12};
static int P_SHIELD = 13, P_NOKF = 0, P_OPENKF = 45;
static int P_DOUBLED[2] = {15, 19}, P_ISOL[2] = {8, 7}, P_SUPP[2] = {11, 9}, P_PSUPP[2] = {2, -7};
static int P_PHAL[2][8] = {{0, 0, 9, 19, 20, 19, 27, 0}, {0, 0, 1, 13, 7, 19, 33, 0}};
static int P_THREATP[2] = {43, 16}, P_THREATM[2] = {35, 24};
static int P_TEMPO = 9;
static int P_BADB[2] = {0, 2};
static int P_RBEHIND[2] = {6, 2};
static int P_PFREE[2] = {0, 4};
static int P_BACKW[2] = {11, -5};
static int P_NPAWN[2] = {1, 3};
static int P_RPAWN[2] = {4, 0};
static int P_CONNR[2] = {2, 1};
static int P_SPACE = 3;
static int P_MINPROT[2] = {-4, 6};
static int P_QKD = 1;
static int P_BLONG[2] = {2, 5};

static inline int cheb(int a, int b) { return std::max(std::abs((a & 7) - (b & 7)), std::abs((a >> 3) - (b >> 3))); }

void init() {
    NNUE::load_embedded();
}

bool nnue_loaded() { return NNUE::loaded(); }
bool nnue_enabled() { return NNUE::enabled(); }
void set_use_nnue(bool on) { NNUE::set_enabled(on); }

static int eval_core(const Position& p, int* mgOut, int* egOut, int* phaseOut) {
    int mg = 0, eg = 0;
    int npm[2] = {0, 0}, pc[2] = {popcount(p.pieces(WHITE, PAWN)), popcount(p.pieces(BLACK, PAWN))};
    int phase = popcount(p.pieces(WHITE, KNIGHT)) + popcount(p.pieces(BLACK, KNIGHT))
              + popcount(p.pieces(WHITE, BISHOP)) + popcount(p.pieces(BLACK, BISHOP))
              + 2 * (popcount(p.pieces(WHITE, ROOK)) + popcount(p.pieces(BLACK, ROOK)))
              + 4 * (popcount(p.pieces(WHITE, QUEEN)) + popcount(p.pieces(BLACK, QUEEN)));
    Bitboard occ = p.occupied();
    int kings[2] = { lsb_index(p.pieces(WHITE, KING)), lsb_index(p.pieces(BLACK, KING)) };

    // 0) material + PSQT (Sonnet 5.5 tables)
    for (Color c : {WHITE, BLACK}) {
        int sg = c == WHITE ? 1 : -1;
        for (int pt = 0; pt < 6; pt++) {
            Bitboard b = p.pieces(c, PieceType(pt + 1));
            while (b) {
                int s = lsb_index(b); pop_lsb(b);
                int idx = c == WHITE ? (s ^ 56) : s;
                mg += sg * (MGV[pt] + mgT[pt][idx]);
                eg += sg * (EGV[pt] + egT[pt][idx]);
            }
        }
    }

    for (Color c : {WHITE, BLACK}) {
        Color them = ~c;
        int sg = c == WHITE ? 1 : -1;
        int smg = 0, seg = 0;
        Bitboard own = p.pieces(c, PAWN), opp = p.pieces(them, PAWN);
        Bitboard oppAtt = pawn_attacks(them, opp);
        Bitboard area = ~(own | p.pieces(c, KING)) & ~oppAtt;
        int eks = kings[them], oks = kings[c];
        Bitboard zone = KingAtt[eks] | (1ULL << eks);
        int na = 0, nw = 0;
        Bitboard b, minAtt = 0;

        b = p.pieces(c, KNIGHT);
        while (b) {
            int s = lsb_index(b); pop_lsb(b);
            Bitboard a = KnightAtt[s];
            int k = popcount(a & area);
            minAtt |= a;
            smg += P_NMOB[0] * (k - 4); seg += P_NMOB[1] * (k - 4);
            if (a & zone) { na++; nw += 2; }
            int rr = relative_rank(c, s >> 3);
            if (rr >= 3 && rr <= 5 && (PawnAtt[them][s] & own) && !(opp & PassedMask[c][s] & ~FileBB[s & 7])) {
                smg += P_OUTPOST[0]; seg += P_OUTPOST[1];
            }
            if (PawnAtt[them][s] & own) { smg += P_MINPROT[0]; seg += P_MINPROT[1]; }
            smg += P_NPAWN[0] * (pc[0] + pc[1] - 8); seg += P_NPAWN[1] * (pc[0] + pc[1] - 8);
            npm[c] += 3;
        }
        b = p.pieces(c, BISHOP);
        while (b) {
            int s = lsb_index(b); pop_lsb(b);
            Bitboard a = bishop_attacks(Square(s), occ);
            int k = popcount(a & area);
            minAtt |= a;
            smg += P_BMOB[0] * (k - 6); seg += P_BMOB[1] * (k - 6);
            if (a & zone) { na++; nw += 2; }
            {
                Bitboard colr = ((1ULL << s) & 0x55AA55AA55AA55AAULL) ? 0x55AA55AA55AA55AAULL : ~0x55AA55AA55AA55AAULL;
                int bp = popcount(own & colr);
                smg -= P_BADB[0] * bp; seg -= P_BADB[1] * bp;
            }
            if (PawnAtt[them][s] & own) { smg += P_MINPROT[0]; seg += P_MINPROT[1]; }
            if (a & 0x0000001818000000ULL) { smg += P_BLONG[0]; seg += P_BLONG[1]; }
            npm[c] += 3;
        }
        if (popcount(p.pieces(c, BISHOP)) >= 2) { smg += P_BPAIR[0]; seg += P_BPAIR[1]; }
        b = p.pieces(c, ROOK);
        while (b) {
            int s = lsb_index(b); pop_lsb(b);
            Bitboard a = rook_attacks(Square(s), occ);
            int k = popcount(a & area);
            smg += P_RMOB[0] * (k - 7); seg += P_RMOB[1] * (k - 7);
            if (a & zone) { na++; nw += 3; }
            Bitboard fb = FileBB[s & 7];
            if (!(fb & (own | opp))) { smg += P_ROPEN[0]; seg += P_ROPEN[1]; }
            else if (!(fb & own)) { smg += P_RSEMI[0]; seg += P_RSEMI[1]; }
            if ((s >> 3) == (c == WHITE ? 6 : 1)) { smg += P_R7[0]; seg += P_R7[1]; }
            if (a & p.pieces(c, ROOK)) { smg += P_CONNR[0]; seg += P_CONNR[1]; }
            smg += P_RPAWN[0] * (pc[0] + pc[1] - 8); seg += P_RPAWN[1] * (pc[0] + pc[1] - 8);
            {
                Bitboard ahead = (s >= 63) ? 0ULL : ~((1ULL << (s + 1)) - 1);
                Bitboard q = own & fb & (c == WHITE ? ahead : ((1ULL << s) - 1));
                while (q) { int x = lsb_index(q); pop_lsb(q); if (!(opp & PassedMask[c][x])) { smg += P_RBEHIND[0]; seg += P_RBEHIND[1]; break; } }
            }
            npm[c] += 5;
        }
        b = p.pieces(c, QUEEN);
        while (b) {
            int s = lsb_index(b); pop_lsb(b);
            Bitboard a = queen_attacks(Square(s), occ);
            int k = popcount(a & area);
            smg += P_QMOB[0] * (k - 14); seg += P_QMOB[1] * (k - 14);
            if (a & zone) { na++; nw += 5; }
            smg += P_QKD * (7 - cheb(s, eks));
            npm[c] += 9;
        }
        if (na >= 2) {
            int d = nw * na, bn = std::min(d * d / 6, 350);
            if (!p.pieces(c, QUEEN)) bn /= 2;
            smg += bn;
        }
        // own king shield
        {
            int f = oks & 7, r = oks >> 3, d = c == WHITE ? 1 : -1;
            Bitboard fr = 0;
            for (int k = 1; k <= 2; k++) { int rr = r + d * k; if (rr >= 0 && rr < 8) fr |= 0xFFULL << (8 * rr); }
            int sh = popcount(own & (FileBB[f] | AdjFilesBB[f]) & fr);
            smg += P_SHIELD * std::min(sh, 3);
            if (!(own & FileBB[f])) smg -= P_NOKF;
            if (!((own | opp) & FileBB[f])) smg -= P_OPENKF;
        }
        // doubled pawns per file
        for (int f = 0; f < 8; f++) {
            int n = popcount(own & FileBB[f]);
            if (n > 1) { smg -= P_DOUBLED[0] * (n - 1); seg -= P_DOUBLED[1] * (n - 1); }
        }
        // pawns
        b = own;
        while (b) {
            int s = lsb_index(b); pop_lsb(b);
            int f = s & 7, r = relative_rank(c, s >> 3);
            bool supported = (PawnAtt[them][s] & own) != 0;
            if (!(own & AdjFilesBB[f])) { smg -= P_ISOL[0]; seg -= P_ISOL[1]; }
            if (supported) { smg += P_SUPP[0]; seg += P_SUPP[1]; }
            else if ((own & AdjFilesBB[f]) &&
                     !(own & AdjFilesBB[f] & ~PassedMask[c][s] & ~(0xFFULL << (8 * (c == WHITE ? (s >> 3) + 1 : (s >> 3) - 1))))) {
                int stp = s + (c == WHITE ? 8 : -8);
                if (stp >= 0 && stp < 64 && (PawnAtt[c][stp] & opp) && !(opp & FileBB[f] & PassedMask[c][s])) {
                    smg -= P_BACKW[0]; seg -= P_BACKW[1];
                }
            }
            if (f < 7 && ((own >> (s + 1)) & 1)) { smg += P_PHAL[0][r]; seg += P_PHAL[1][r]; }
            if (!(opp & PassedMask[c][s])) {
                smg += PASS_MG[r]; seg += PASS_EG[r];
                if (supported) { smg += P_PSUPP[0]; seg += P_PSUPP[1]; }
                int stop = s + (c == WHITE ? 8 : -8);
                seg += (cheb(eks, stop) - cheb(oks, stop)) * r;
                {
                    Bitboard path = FileBB[f] & PassedMask[c][s];
                    if (!(path & occ)) { smg += P_PFREE[0] * r; seg += P_PFREE[1] * r; }
                }
                if (p.board[stop] != NO_PIECE) { smg -= PASS_MG[r] / 2; seg -= PASS_EG[r] / 4; }
            }
        }
        // space
        if (P_SPACE) {
            Bitboard cen = (FileBB[2] | FileBB[3] | FileBB[4] | FileBB[5]) & (c == WHITE ? 0x00000000FFFFFF00ULL : 0x00FFFFFF00000000ULL);
            Bitboard safe = cen & ~own & ~oppAtt;
            int pcs = popcount(p.pieces(c));
            smg += P_SPACE * popcount(safe) * std::max(0, pcs - 3) / 16;
        }
        // threats: pawns hitting pieces, minors hitting rooks / queens
        {
            Bitboard pAtt = pawn_attacks(c, own);
            Bitboard minors = p.pieces(them, KNIGHT) | p.pieces(them, BISHOP);
            Bitboard majors = p.pieces(them, ROOK) | p.pieces(them, QUEEN);
            int tp = popcount(pAtt & (minors | majors));
            smg += P_THREATP[0] * tp; seg += P_THREATP[1] * tp;
            int tm = popcount(minAtt & majors);
            smg += P_THREATM[0] * tm; seg += P_THREATM[1] * tm;
        }
        mg += sg * smg; eg += sg * seg;
    }

    int ph = std::min(phase, 24);
    int sc = (mg * ph + eg * (24 - ph)) / 24;
    int strong = sc > 0 ? WHITE : BLACK;
    if (pc[strong] == 0 && npm[strong] - npm[strong ^ 1] <= 3) sc /= 4;
    if (npm[0] == 3 && npm[1] == 3 && popcount(p.pieces(WHITE, BISHOP)) == 1 && popcount(p.pieces(BLACK, BISHOP)) == 1) {
        bool wl = (p.pieces(WHITE, BISHOP) & 0x55AA55AA55AA55AAULL) != 0;
        bool bl = (p.pieces(BLACK, BISHOP) & 0x55AA55AA55AA55AAULL) != 0;
        if (wl != bl) sc = sc * 3 / 5;
    }
    {
        int st = npm[0] > npm[1] ? WHITE : BLACK, wk = st ^ 1;
        if (pc[wk] == 0 && npm[st] - npm[wk] >= 5) {
            int wks = kings[wk], sks = kings[st];
            int fd = std::max(3 - (wks & 7), (wks & 7) - 4);
            int rd = std::max(3 - (wks >> 3), (wks >> 3) - 4);
            int bonus = 10 * (fd + rd) + 4 * (14 - (std::abs((wks & 7) - (sks & 7)) + std::abs((wks >> 3) - (sks >> 3))));
            sc += st == WHITE ? bonus : -bonus;
        }
    }
    if (mgOut) *mgOut = mg;
    if (egOut) *egOut = eg;
    if (phaseOut) *phaseOut = ph;
    return sc;
}

int evaluate_white(const Position& pos, int* mgOut, int* egOut, int* phaseOut) {
    return eval_core(pos, mgOut, egOut, phaseOut);
}

int evaluate(const Position& pos) {
    int sc = eval_core(pos, nullptr, nullptr, nullptr);
    int v = (pos.side == WHITE ? sc : -sc) + P_TEMPO;
    if (NNUE::enabled()) {
        int n = NNUE::output(pos.nnueAcc, pos.side, popcount(pos.occupied()));
        if (NNUE::absolute()) return n;
        const int c = NNUE::residual_clamp();
        if (n > c) n = c;
        else if (n < -c) n = -c;
        v += n;
    }
    return v;
}

bool set_param(const std::string& name, int value) {
    (void)name; (void)value;
    return false;
}

void print_params() {
    if (!NNUE::loaded()) {
        printf("HCE (Sonnet 5.5 tables) + no NNUE\n");
        return;
    }
    printf("HCE (Sonnet 5.5 tables) + %s (768->%d%s)\n",
           NNUE::absolute() ? "NNUE absolute" : "NNUE residual",
           NNUE::hidden(), NNUE::absolute() ? ", replaces HCE" : "");
}

} // namespace Eval
