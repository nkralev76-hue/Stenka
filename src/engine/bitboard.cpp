// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Bitboard tables: leaper attacks, magic sliders, between/line tables, pawn masks.
#include "bitboard.h"

Bitboard KnightAtt[64], KingAtt[64], PawnAtt[2][64], Between[64][64], LineBB[64][64];
Bitboard FileBB[8], AdjFilesBB[8], RankBB[8], PassedMask[2][64];
MagicEntry RookMagics[64], BishopMagics[64];

namespace {

uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
uint64_t rng64() {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
inline uint64_t sparse_rand() { return rng64() & rng64() & rng64(); }

// Slow ray attack with a direction (df, dr).
Bitboard ray_attacks(Square s, int df, int dr, Bitboard occ) {
    Bitboard att = 0;
    int f = file_of(s) + df, r = rank_of(s) + dr;
    while (f >= 0 && f < 8 && r >= 0 && r < 8) {
        Square t = make_sq(f, r);
        att |= 1ULL << t;
        if (occ & (1ULL << t)) break;
        f += df;
        r += dr;
    }
    return att;
}

template <bool ROOK>
Bitboard slow_attacks(Square s, Bitboard occ) {
    Bitboard att = 0;
    const int rookDirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const int bishopDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    const int(*dirs)[2] = ROOK ? rookDirs : bishopDirs;
    for (int i = 0; i < 4; i++) att |= ray_attacks(s, dirs[i][0], dirs[i][1], occ);
    return att;
}

template <bool ROOK>
Bitboard relevant_mask(Square s) {
    Bitboard m = 0;
    const int rookDirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const int bishopDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    const int(*dirs)[2] = ROOK ? rookDirs : bishopDirs;
    for (int i = 0; i < 4; i++) {
        int f = file_of(s) + dirs[i][0], r = rank_of(s) + dirs[i][1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int nf = f + dirs[i][0], nr = r + dirs[i][1];
            if (nf < 0 || nf >= 8 || nr < 0 || nr >= 8) break; // edge square is not relevant
            m |= 1ULL << make_sq(f, r);
            f = nf;
            r = nr;
        }
    }
    return m;
}

template <bool ROOK>
void init_magic_table() {
    // One persistent pool per piece kind: the magic entries keep raw pointers into it.
    static std::vector<Bitboard> pool;
    MagicEntry* magics = ROOK ? RookMagics : BishopMagics;
    // allocate
    size_t total = 0;
    for (Square s = SQ_A1; s <= SQ_H8; s++) {
        magics[s].mask = relevant_mask<ROOK>(s);
        int bits = popcount(magics[s].mask);
        magics[s].shift = 64 - bits;
        total += size_t(1) << bits;
    }
    pool.assign(total, 0);
    size_t off = 0;
    for (Square s = SQ_A1; s <= SQ_H8; s++) {
        magics[s].att = pool.data() + off;
        off += size_t(1) << (64 - magics[s].shift);
    }
    for (Square s = SQ_A1; s <= SQ_H8; s++) {
        Bitboard mask = magics[s].mask;
        int bits = popcount(mask);
        int shifts[64], n = 0;
        for (Bitboard m = mask; m; pop_lsb(m)) shifts[n++] = lsb_index(m);
        int count = 1 << bits;
        std::vector<int> subset(count);
        for (int i = 0; i < count; i++) subset[i] = i;
        std::vector<Bitboard> refs(count);
        for (int i = 0; i < count; i++) {
            Bitboard occ = 0;
            for (int j = 0; j < n; j++)
                if (i & (1 << j)) occ |= 1ULL << shifts[j];
            refs[i] = slow_attacks<ROOK>(s, occ);
        }
        // hash attacks to compare easily: store index of first occurrence
        std::vector<int> used(count, -1);
        for (;;) {
            Bitboard magic = sparse_rand();
            if (popcount((mask * magic) >> 56) < 6) continue;
            std::fill(used.begin(), used.end(), -1);
            bool ok = true;
            for (int i = 0; i < count; i++) {
                Bitboard occ = 0;
                for (int j = 0; j < n; j++)
                    if (i & (1 << j)) occ |= 1ULL << shifts[j];
                int idx = int((occ * magic) >> magics[s].shift);
                if (used[idx] == -1) used[idx] = i;
                else if (refs[used[idx]] != refs[i]) { ok = false; break; }
            }
            if (ok) {
                magics[s].magic = magic;
                for (int i = 0; i < count; i++) {
                    Bitboard occ = 0;
                    for (int j = 0; j < n; j++)
                        if (i & (1 << j)) occ |= 1ULL << shifts[j];
                    int idx = int((occ * magic) >> magics[s].shift);
                    const_cast<Bitboard*>(magics[s].att)[idx] = refs[i];
                }
                break;
            }
        }
    }
    // keep the attack table pool alive: the magic entries point into it
}

} // namespace

void init_bitboards() {
    for (int f = 0; f < 8; f++) {
        FileBB[f] = 0x0101010101010101ULL << f;
        RankBB[f] = 0xFFULL << (8 * f);
    }
    for (int f = 0; f < 8; f++) {
        Bitboard a = 0;
        if (f > 0) a |= FileBB[f - 1];
        if (f < 7) a |= FileBB[f + 1];
        AdjFilesBB[f] = a;
    }
    const int kn[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
    for (Square s = SQ_A1; s <= SQ_H8; s++) {
        KnightAtt[s] = KingAtt[s] = 0;
        for (int i = 0; i < 8; i++) {
            int f = file_of(s) + kn[i][0], r = rank_of(s) + kn[i][1];
            if (f >= 0 && f < 8 && r >= 0 && r < 8) KnightAtt[s] |= 1ULL << make_sq(f, r);
        }
        for (int df = -1; df <= 1; df++)
            for (int dr = -1; dr <= 1; dr++) {
                if (!df && !dr) continue;
                int f = file_of(s) + df, r = rank_of(s) + dr;
                if (f >= 0 && f < 8 && r >= 0 && r < 8) KingAtt[s] |= 1ULL << make_sq(f, r);
            }
        PawnAtt[WHITE][s] = PawnAtt[BLACK][s] = 0;
        if (rank_of(s) < 7) {
            if (file_of(s) > 0) PawnAtt[WHITE][s] |= 1ULL << (s + 7);
            if (file_of(s) < 7) PawnAtt[WHITE][s] |= 1ULL << (s + 9);
        }
        if (rank_of(s) > 0) {
            if (file_of(s) > 0) PawnAtt[BLACK][s] |= 1ULL << (s - 9);
            if (file_of(s) < 7) PawnAtt[BLACK][s] |= 1ULL << (s - 7);
        }
        // passed pawn masks
        int f = file_of(s), r = rank_of(s);
        Bitboard front = FileBB[f] | AdjFilesBB[f];
        Bitboard aheadW = 0, aheadB = 0;
        for (int rr = r + 1; rr < 8; rr++) aheadW |= RankBB[rr];
        for (int rr = r - 1; rr >= 0; rr--) aheadB |= RankBB[rr];
        PassedMask[WHITE][s] = front & aheadW;
        PassedMask[BLACK][s] = front & aheadB;
    }
    init_magic_table<true>();
    init_magic_table<false>();

    const int dirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}};
    for (Square a = SQ_A1; a <= SQ_H8; a++)
        for (Square b = SQ_A1; b <= SQ_H8; b++) {
            Between[a][b] = 0;
            LineBB[a][b] = 0;
            if (a == b) continue;
            for (int d = 0; d < 8; d++) {
                int df = dirs[d][0], dr = dirs[d][1];
                // is b on the ray from a in direction d?
                int f = file_of(a) + df, r = rank_of(a) + dr, steps = 1;
                Bitboard path = 0;
                bool found = false;
                while (f >= 0 && f < 8 && r >= 0 && r < 8) {
                    Square s = make_sq(f, r);
                    if (s == b) { found = true; break; }
                    path |= 1ULL << s;
                    f += df;
                    r += dr;
                    steps++;
                }
                if (found) {
                    Between[a][b] = path;
                    // full line
                    Bitboard line = 0;
                    int ff = file_of(a), rr = rank_of(a);
                    while (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) { line |= 1ULL << make_sq(ff, rr); ff += df; rr += dr; }
                    ff = file_of(a) - df; rr = rank_of(a) - dr;
                    while (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) { line |= 1ULL << make_sq(ff, rr); ff -= df; rr -= dr; }
                    LineBB[a][b] = line;
                    break;
                }
                (void)steps;
            }
        }
}
