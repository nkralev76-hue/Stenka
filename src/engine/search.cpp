// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Search: port of the Sonnet 5.5 search algorithm to Stenka's Position API.
// PVS alpha-beta, aspiration, TT, null move, ProbCut, IIR, LMR with corrections,
// singular extensions, capture history, continuation history, correction history,
// late move / futility / SEE / history pruning only at non-PV nodes.
#include "search.h"
#include "eval.h"
#include "see.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

// Move to UCI text (defined in uci.cpp)
std::string move_to_str(Move m);

extern Key ZobPiece[16][64], ZobCastling[16], ZobSide, ZobEp[8];

namespace Search {

Tunables T;

namespace {

using Clock = std::chrono::steady_clock;
Clock::time_point startTime;
int64_t elapsed() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - startTime).count();
}

constexpr int VALUE_NONE = 32001;
constexpr int MATE_BOUND = MATE - MAX_PLY;
constexpr int PC_NONE = 12;
static const int SEEV[6] = {100, 320, 330, 500, 900, 20000};

// ---------------------------------------------------------------------------------------------
// Transposition table
// ---------------------------------------------------------------------------------------------
enum Bound : uint8_t { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

#pragma pack(push, 1)
struct TTEntry {
    uint64_t key;
    int16_t value;
    int16_t eval;
    uint32_t move;
    uint16_t depth;
    uint8_t bound;
    uint8_t gen;
};
#pragma pack(pop)
struct TTSlot { uint64_t chk, data; };
struct TTBucket { TTSlot e[4]; };
static_assert(sizeof(TTBucket) == 64, "TTBucket");

std::vector<TTBucket> TT;
size_t TTMask = 0;
int TTGen = 1;
int TTAge = 0;
size_t TTSize = 0;

void tt_resize_internal(int mb) {
    size_t n = 1;
    while (n * 2 * sizeof(TTBucket) <= size_t(mb) * 1024 * 1024) n *= 2;
    TT.assign(n, TTBucket{});
    TTMask = n - 1;
    TTSize = n * sizeof(TTBucket);
}

void tt_new_generation() {
    TTAge++;
}

static inline void prefetch_tt(const Position& pos) {
    __builtin_prefetch(&TT[pos.key & TTMask], 0, 1);
}

static inline uint32_t move_to_sonnet(Move m) {
    if (m == MOVE_NONE) return 0;
    int fl = move_flag(m);
    uint32_t lo = uint32_t(m & 0xFFF);
    if (fl <= MF_EP) return lo | (uint32_t(fl) << 12);
    int p = int(promo_type(m)) - 2;
    uint32_t sfl = (fl == MF_PROMO ? 8u : 12u) | uint32_t(p);
    return lo | (sfl << 12);
}
static inline Move sonnet_to_move(uint32_t s) {
    if (!s) return MOVE_NONE;
    int f = int((s >> 12) & 15);
    uint32_t lo = s & 0xFFF;
    if (f <= 5) return Move(lo | (uint32_t(f) << 14));
    if (f >= 8 && f <= 11) return Move(lo | (uint32_t(f & 3) << 12) | (uint32_t(MF_PROMO) << 14));
    if (f >= 12 && f <= 15) return Move(lo | (uint32_t(f & 3) << 12) | (uint32_t(MF_PROMO_CAP) << 14));
    return MOVE_NONE;
}
static inline uint64_t packTT(uint32_t m, int score, int eval, int depth, int bound, int age) {
    return uint64_t(m) | (uint64_t(uint16_t(int16_t(score))) << 16) | (uint64_t(uint16_t(int16_t(eval))) << 32) |
           (uint64_t(uint8_t(depth)) << 48) | (uint64_t(uint8_t(bound | ((age & 63) << 2))) << 56);
}

TTEntry* tt_probe(const Position& pos, bool& found) {
    thread_local TTEntry decoded;
    TTBucket& c = TT[pos.key & TTMask];
    for (int i = 0; i < 4; i++) {
        uint64_t dt = __atomic_load_n(&c.e[i].data, __ATOMIC_RELAXED);
        uint64_t ck = __atomic_load_n(&c.e[i].chk, __ATOMIC_RELAXED);
        if (dt && (ck ^ dt) == pos.key) {
            decoded.key = pos.key;
            decoded.move = sonnet_to_move(uint32_t(dt & 0xFFFF));
            decoded.value = int16_t(dt >> 16);
            decoded.eval = int16_t(dt >> 32);
            decoded.depth = uint16_t((dt >> 48) & 0xFF);
            decoded.bound = uint8_t((dt >> 56) & 3);
            decoded.gen = 1;
            found = true;
            return &decoded;
        }
    }
    found = false;
    return nullptr;
}

void tt_store(const Position& pos, int value, Move move, int depth, Bound bound, int ply, int eval) {
    TTBucket& c = TT[pos.key & TTMask];
    uint32_t m = move_to_sonnet(move);
    TTSlot* rep = nullptr;
    int worst = 1 << 30;
    for (int i = 0; i < 4; i++) {
        uint64_t dt = __atomic_load_n(&c.e[i].data, __ATOMIC_RELAXED);
        uint64_t ck = __atomic_load_n(&c.e[i].chk, __ATOMIC_RELAXED);
        if (!dt) { rep = &c.e[i]; break; }
        int ed = int((dt >> 48) & 0xFF), eage = int(((dt >> 56) >> 2) & 63);
        if ((ck ^ dt) == pos.key) {
            if (!m) m = uint32_t(dt & 0xFFFF);
            if (bound != BOUND_EXACT && eage == (TTAge & 63) && ed > depth + 3) return;
            rep = &c.e[i];
            break;
        }
        int val = ed - 8 * ((TTAge - eage) & 63);
        if (val < worst) { worst = val; rep = &c.e[i]; }
    }
    int stScore = (value >= MATE_BOUND) ? value + ply : (value <= -MATE_BOUND ? value - ply : value);
    uint64_t nd = packTT(m, stScore, eval, std::max(depth, 0), bound, TTAge);
    __atomic_store_n(&rep->data, nd, __ATOMIC_RELAXED);
    __atomic_store_n(&rep->chk, pos.key ^ nd, __ATOMIC_RELAXED);
}

int tt_value(const TTEntry& e, int ply) {
    int v = e.value;
    if (v >= MATE_BOUND) v -= ply;
    else if (v <= -MATE_BOUND) v += ply;
    return v;
}

// ---------------------------------------------------------------------------------------------
// Search state / histories
// ---------------------------------------------------------------------------------------------
struct Stack {
    Move killer[2];
    int eval;
    int pc;
    int to;
    Move move;
};

// Per-thread search state, kept in a pool indexed by threadId so the main
// thread's histories persist across searches even though UCI runs each search
// on a fresh worker thread, and so helpers share the same layout.
constexpr int MAX_THREADS = 16;
struct ThreadState {
    Stack ss_[MAX_PLY + 8];
    Move pvT_[MAX_PLY + 2][MAX_PLY + 2];
    int pvLen_[MAX_PLY + 2];
    int16_t histTab_[2][64][64];
    int16_t contHist_[12][64][12][64];
    int16_t capHist_[12][64][6];
    Move counterT_[12][64];
    int16_t corrTab_[2][16384];
    uint64_t keysArr_[1200];
    int kbase_ = 0;
    uint64_t nodesCount_ = 0;
    uint64_t rootNodes_[4096];
    uint64_t tbHits_ = 0;
    uint64_t ttHits_ = 0;
    int64_t gSelDepth_ = 0;
};
ThreadState TS[MAX_THREADS];
thread_local int threadId = 0;
#define ss (TS[threadId].ss_)
#define pvT (TS[threadId].pvT_)
#define pvLen (TS[threadId].pvLen_)
#define histTab (TS[threadId].histTab_)
#define contHist (TS[threadId].contHist_)
#define capHist (TS[threadId].capHist_)
#define counterT (TS[threadId].counterT_)
#define corrTab (TS[threadId].corrTab_)
#define keysArr (TS[threadId].keysArr_)
#define kbase (TS[threadId].kbase_)
#define nodesCount (TS[threadId].nodesCount_)
#define rootNodes (TS[threadId].rootNodes_)
#define tbHits (TS[threadId].tbHits_)
#define ttHits (TS[threadId].ttHits_)
#define gSelDepth (TS[threadId].gSelDepth_)
int lmrT[64][64];

std::atomic<bool> stopSearch{false};
std::atomic<bool> stopFlag{false};
uint64_t nodeLimit = 0;
bool nodesLimited = false;
std::atomic<bool> timeLimited{false};
int64_t softLimitMs = INT64_MAX;
int64_t hardLimitMs = INT64_MAX;
std::mutex searchStateMutex;
bool ponderActive = false;
std::atomic<uint64_t> goGeneration{0};
uint64_t publishedNodes[MAX_THREADS] = {};
int activeThreads = 1;

inline void publishNodes() {
    __atomic_store_n(&publishedNodes[threadId], nodesCount, __ATOMIC_RELAXED);
}

uint64_t totalNodes() {
    uint64_t t = 0;
    for (int i = 0; i < activeThreads; i++) t += __atomic_load_n(&publishedNodes[i], __ATOMIC_RELAXED);
    return t;
}

inline void checkTime() {
    publishNodes();
    if (nodesLimited && nodesCount >= nodeLimit) {
        stopSearch.store(true, std::memory_order_relaxed);
        return;
    }
    if (timeLimited.load(std::memory_order_relaxed) && elapsed() >= hardLimitMs)
        stopSearch.store(true, std::memory_order_relaxed);
}

inline void tick_node() {
    nodesCount++;
    if ((nodesCount & 2047) == 0) checkTime();
}

inline bool stopped() { return stopSearch.load(std::memory_order_relaxed); }

static const int SKIP_SIZE[20] = {1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4};
static const int SKIP_PHASE[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

static inline int ptype_index(PieceType pt) { return int(pt) - 1; }
static inline int piece_code(Piece p) {
    if (p == NO_PIECE) return PC_NONE;
    return int(color_of(p)) * 6 + int(type_of(p)) - 1;
}
static inline bool quiet_flag(int fl) { return fl < MF_CAPTURE; }
static inline bool promo_flag(int fl) { return fl == MF_PROMO || fl == MF_PROMO_CAP; }
static inline int cap_type(const Position& pos, int fl, Square to) {
    if (fl == MF_EP) return 0; // PAWN
    if (pos.board[to] != NO_PIECE) return ptype_index(type_of(pos.board[to]));
    return 0; // PAWN for empty destination (quiet promotion ordering)
}
static inline int corr_index(const Position& pos) {
    uint64_t h = (uint64_t(pos.byType[PAWN] & pos.byColor[WHITE]) * 0x9E3779B97F4A7C15ULL) ^
                 (uint64_t(pos.byType[PAWN] & pos.byColor[BLACK]) * 0xC2B2AE3D27D4EB4FULL);
    return int((h >> 40) & 16383);
}
inline void updH(int16_t& h, int b) {
    h = int16_t(int(h) + b - int(h) * std::abs(b) / 16384);
}

inline bool isDraw(const Position& pos, int ply) {
    if (pos.halfmove >= 100) return true;
    if (!pos.byType[PAWN] && !(pos.byType[ROOK] | pos.byType[QUEEN])) {
        if (popcount(pos.byType[KNIGHT] | pos.byType[BISHOP]) <= 1) return true;
    }
    int idx = kbase + ply;
    for (int i = 4; i <= pos.halfmove && idx - i >= 0; i += 2)
        if (keysArr[idx - i] == pos.key) return true;
    return false;
}

inline void do_null(Position& pos) {
    StateInfo* nst = pos.st + 1;
    Color us = pos.side;
    Key k = pos.key;
    if (pos.ep != SQ_NONE) k ^= ZobEp[file_of(pos.ep)];
    nst->castling = pos.castling;
    nst->ep = SQ_NONE;
    nst->halfmove = pos.halfmove + 1;
    nst->captured = NO_PIECE;
    nst->pawnKey = pos.pawnKey;
    k ^= ZobSide;
    nst->key = k;
    pos.st = nst;
    pos.key = k;
    pos.side = ~us;
    pos.ep = SQ_NONE;
    pos.halfmove++;
    pos.gamePly++;
    nst->checkers = 0;
}
inline void undo_null(Position& pos) {
    StateInfo* prev = pos.st - 1;
    pos.side = ~pos.side;
    pos.st = prev;
    pos.key = prev->key;
    pos.pawnKey = prev->pawnKey;
    pos.castling = prev->castling;
    pos.ep = prev->ep;
    pos.halfmove = prev->halfmove;
    pos.gamePly--;
}

// Does the given (pseudo-legal) move give check? Used by pruning decisions and LMR.
bool move_gives_check(const Position& pos, Move m) {
    Color us = pos.side, them = ~us;
    Square from = from_sq(m), to = to_sq(m);
    Square ksq = pos.king_sq(them);
    int flag = move_flag(m);

    Bitboard occ = pos.occupied();
    occ ^= 1ULL << from;
    if (flag == MF_CAPTURE || flag == MF_PROMO_CAP) occ ^= 1ULL << to;
    else if (flag == MF_EP) occ ^= 1ULL << Square(int(to) + (us == WHITE ? -8 : 8));
    occ |= 1ULL << to;

    PieceType pt = type_of(pos.board[from]);
    if (flag == MF_PROMO || flag == MF_PROMO_CAP) pt = promo_type(m);
    Bitboard att = 0;
    switch (pt) {
        case PAWN:   att = PawnAtt[us][to]; break;
        case KNIGHT: att = KnightAtt[to]; break;
        case BISHOP: att = bishop_attacks(to, occ); break;
        case ROOK:   att = rook_attacks(to, occ); break;
        case QUEEN:  att = queen_attacks(to, occ); break;
        case KING:   att = KingAtt[to]; break;
        default: break;
    }
    if (att & (1ULL << ksq)) return true;

    if (flag == MF_KCASTLE || flag == MF_QCASTLE) {
        Square rt = us == WHITE ? (flag == MF_KCASTLE ? SQ_F1 : SQ_D1)
                                : (flag == MF_KCASTLE ? SQ_F8 : SQ_D8);
        if (rook_attacks(rt, occ) & (1ULL << ksq)) return true;
    }

    Bitboard sliders = (pos.pieces(us, BISHOP) | pos.pieces(us, ROOK) | pos.pieces(us, QUEEN))
                     & ~(1ULL << from);
    if (!sliders) return false;
    Bitboard oldOcc = pos.occupied();
    Bitboard oldHits = ((bishop_attacks(ksq, oldOcc) & (pos.pieces(us, BISHOP) | pos.pieces(us, QUEEN)))
                      | (rook_attacks(ksq, oldOcc) & (pos.pieces(us, ROOK) | pos.pieces(us, QUEEN))));
    Bitboard newHits = ((bishop_attacks(ksq, occ) & (pos.pieces(us, BISHOP) | pos.pieces(us, QUEEN)))
                      | (rook_attacks(ksq, occ) & (pos.pieces(us, ROOK) | pos.pieces(us, QUEEN))));
    return (newHits & ~oldHits & sliders) != 0;
}

// ---------------------------------------------------------------------------------------------
// Quiescence
// ---------------------------------------------------------------------------------------------
int qsearch(Position& pos, int alpha, int beta, int ply) {
    tick_node();
    if (stopped()) return 0;
    if (ply > gSelDepth) gSelDepth = ply;
    if (ply >= MAX_PLY - 2) return Eval::evaluate(pos);
    bool inCheck = pos.checkers() != 0;
    bool pvNode = beta - alpha > 1;

    bool ttHit = false;
    Move ttMove = MOVE_NONE;
    int ttEval = VALUE_NONE;
    if (T.useTT && T.useQTT) {
        bool found = false;
        TTEntry* e = tt_probe(pos, found);
        if (found) {
            ttHit = true;
            ttMove = e->move;
            ttEval = e->eval;
            int s = tt_value(*e, ply);
            int bd = e->bound;
            if (!pvNode && (bd == BOUND_EXACT || (bd == BOUND_LOWER && s >= beta) || (bd == BOUND_UPPER && s <= alpha))) {
                ttHits++;
                return s;
            }
        }
    }
    (void)ttHit;

    int stand = -INF, best;
    if (inCheck) best = -MATE + ply;
    else {
        stand = (ttEval != VALUE_NONE) ? ttEval : Eval::evaluate(pos);
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
        best = stand;
    }

    Move mv[256];
    int sc[256];
    int n = 0;
    generate_moves(pos, [&](Move m) { mv[n++] = m; }, !inCheck);
    for (int i = 0; i < n; i++) {
        Move m = mv[i];
        int fl = move_flag(m);
        Square from = from_sq(m), to = to_sq(m);
        if (m == ttMove) sc[i] = 1000000;
        else if (fl >= MF_CAPTURE) {
            int v = cap_type(pos, fl, to);
            int ft = ptype_index(type_of(pos.board[from]));
            sc[i] = 10 * v - ft + 10000;
            if (promo_flag(fl)) sc[i] += (promo_type(m) == QUEEN) ? 5000 : -5000;
        } else sc[i] = histTab[pos.side][from][to];
    }

    Move bestMove = MOVE_NONE;
    int origAlpha = alpha;
    for (int i = 0; i < n; i++) {
        int bi = i;
        for (int j = i + 1; j < n; j++) if (sc[j] > sc[bi]) bi = j;
        std::swap(mv[i], mv[bi]);
        std::swap(sc[i], sc[bi]);
        Move m = mv[i];
        int fl = move_flag(m);
        Square from = from_sq(m), to = to_sq(m);
        if (!inCheck && fl >= MF_CAPTURE) {
            if (!promo_flag(fl)) {
                int v = cap_type(pos, fl, to);
                if (stand + SEEV[v] + 200 < alpha) continue;
                int ft = ptype_index(type_of(pos.board[from]));
                if (SEEV[v] < SEEV[ft] && see(pos, m) < 0) continue;
            }
        }
        if (!is_legal(pos, m)) continue;
        do_move(pos, m);
        prefetch_tt(pos);
        int s = -qsearch(pos, -beta, -alpha, ply + 1);
        undo_move(pos, m);
        if (stopped()) return 0;
        if (s > best) {
            best = s;
            if (s > alpha) {
                alpha = s;
                bestMove = m;
                if (s >= beta) break;
            }
        }
    }

    if (T.useTT && T.useQTT) {
        int bnd = (best >= beta) ? BOUND_LOWER : (best > origAlpha ? BOUND_EXACT : BOUND_UPPER);
        tt_store(pos, best, bestMove, 0, Bound(bnd), ply, inCheck ? VALUE_NONE : stand);
    }
    return best;
}

// ---------------------------------------------------------------------------------------------
// Principal variation search
// ---------------------------------------------------------------------------------------------
int search(Position& pos, int depth, int alpha, int beta, int ply, bool pv, bool cutNode, Move excluded) {
    pvLen[ply] = ply;
    tick_node();
    if (stopped()) return 0;
    keysArr[kbase + ply] = pos.key;
    bool inCheck = pos.checkers() != 0;
    if (ply > 0 && isDraw(pos, ply)) return 0;
    if (ply >= MAX_PLY - 2) return inCheck ? 0 : Eval::evaluate(pos);
    if (inCheck) depth++;
    if (depth <= 0) return qsearch(pos, alpha, beta, ply);
    if (ply > gSelDepth) gSelDepth = ply;
    alpha = std::max(alpha, -MATE + ply);
    beta = std::min(beta, MATE - ply - 1);
    if (alpha >= beta) return alpha;

    ss[ply + 1].killer[0] = ss[ply + 1].killer[1] = MOVE_NONE;
    ss[ply + 2].killer[0] = ss[ply + 2].killer[1] = MOVE_NONE;

    Color us = pos.side;
    bool ttHit = false;
    Move ttMove = MOVE_NONE;
    int ttScore = 0, ttDepth = -1, ttBound = 0, ttEval = VALUE_NONE;
    if (T.useTT) {
        bool found = false;
        TTEntry* e = tt_probe(pos, found);
        if (found) {
            ttHit = true;
            ttMove = e->move;
            ttScore = tt_value(*e, ply);
            ttDepth = e->depth;
            ttBound = e->bound;
            ttEval = e->eval;
            if (!pv && excluded == MOVE_NONE && ttDepth >= depth && pos.halfmove < 90 &&
                (ttBound == BOUND_EXACT || (ttBound == BOUND_LOWER && ttScore >= beta) || (ttBound == BOUND_UPPER && ttScore <= alpha))) {
                ttHits++;
                return ttScore;
            }
        }
    }
    bool ttCapture = ttMove != MOVE_NONE && move_flag(ttMove) >= MF_CAPTURE;

    int staticEval = VALUE_NONE, ev = VALUE_NONE, rawEval = VALUE_NONE;
    bool improving = false;
    if (!inCheck) {
        rawEval = (ttEval != VALUE_NONE) ? ttEval : Eval::evaluate(pos);
        staticEval = rawEval + int(corrTab[us][corr_index(pos)]) / 256;
        staticEval = std::max(-MATE_BOUND + 1, std::min(MATE_BOUND - 1, staticEval));
        ev = staticEval;
        if (ttHit && std::abs(ttScore) < MATE_BOUND &&
            (ttBound == BOUND_EXACT || (ttBound == BOUND_LOWER && ttScore > ev) || (ttBound == BOUND_UPPER && ttScore < ev)))
            ev = ttScore;
    }
    ss[ply].eval = staticEval;
    if (!inCheck) {
        int prev = (ply >= 2) ? ss[ply - 2].eval : VALUE_NONE;
        if (prev == VALUE_NONE && ply >= 4) prev = ss[ply - 4].eval;
        improving = prev != VALUE_NONE && staticEval > prev;
    }
    bool prevNull = ply > 0 && ss[ply - 1].move == MOVE_NONE;

    if (!pv && !inCheck) {
        // reverse futility pruning
        if (depth <= 7 && ev - 75 * depth + (improving ? 40 : 0) >= beta && std::abs(beta) < MATE_BOUND) {
            return ev;
        }
        // razoring
        if (depth <= 3 && ev + 220 * depth < alpha) {
            int q = qsearch(pos, alpha, beta, ply);
            if (q <= alpha) return q;
        }
        // null move pruning
        if (excluded == MOVE_NONE && !prevNull && ply > 0 && depth >= 3 && ev >= beta && std::abs(beta) < MATE_BOUND &&
            (pos.byColor[us] & ~(pos.byType[PAWN] | pos.byType[KING])) &&
            !(ttHit && ttBound == BOUND_UPPER && ttScore < beta)) {
            int R = 3 + depth / 3 + std::min((ev - beta) / 200, 3);
            do_null(pos);
            prefetch_tt(pos);
            ss[ply].pc = PC_NONE;
            ss[ply].move = MOVE_NONE;
            ss[ply].to = 0;
            int s = -search(pos, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cutNode, MOVE_NONE);
            undo_null(pos);
            if (stopped()) return 0;
            if (s >= beta) return s >= MATE_BOUND ? beta : s;
        }
        // ProbCut
        if (excluded == MOVE_NONE && depth >= 5 && std::abs(beta) < MATE_BOUND) {
            int pb = beta + 170 - (improving ? 50 : 0);
            if (!(ttHit && ttDepth >= depth - 3 && ttScore < pb && ttBound != BOUND_LOWER)) {
                Move cm[256];
                int cn = 0;
                generate_moves(pos, [&](Move m) { cm[cn++] = m; }, true);
                for (int i = 0; i < cn; i++) {
                    Move m = cm[i];
                    int fl = move_flag(m);
                    if (fl < MF_CAPTURE) continue;
                    if (see(pos, m) < pb - staticEval) continue;
                    if (!is_legal(pos, m)) continue;
                    Square from = from_sq(m), to = to_sq(m);
                    int pcm = piece_code(pos.board[from]);
                    do_move(pos, m);
                    prefetch_tt(pos);
                    ss[ply].pc = pcm;
                    ss[ply].to = to;
                    ss[ply].move = m;
                    int s = -qsearch(pos, -pb, -pb + 1, ply + 1);
                    if (s >= pb)
                        s = -search(pos, depth - 4, -pb, -pb + 1, ply + 1, false, !cutNode, MOVE_NONE);
                    undo_move(pos, m);
                    if (stopped()) return 0;
                    if (s >= pb) {
                        if (T.useTT) tt_store(pos, s, m, depth - 3, BOUND_LOWER, ply, rawEval);
                        return s;
                    }
                }
            }
        }
    }

    // internal iterative reduction
    if (depth >= 4 && ttMove == MOVE_NONE) depth--;

    Move mv[256];
    int sc[256];
    int hs[256];
    int n = 0;
    generate_moves(pos, [&](Move m) { mv[n++] = m; }, false);
    int prevPc = (ply >= 1) ? ss[ply - 1].pc : PC_NONE;
    int prevTo = (ply >= 1) ? ss[ply - 1].to : 0;
    int prev2Pc = (ply >= 2) ? ss[ply - 2].pc : PC_NONE;
    int prev2To = (ply >= 2) ? ss[ply - 2].to : 0;
    Move counter = (prevPc != PC_NONE) ? counterT[prevPc][prevTo] : MOVE_NONE;

    for (int i = 0; i < n; i++) {
        Move m = mv[i];
        int fl = move_flag(m);
        Square from = from_sq(m), to = to_sq(m);
        hs[i] = 0;
        if (m == ttMove) sc[i] = 10000000;
        else if (fl >= MF_CAPTURE) {
            int v = cap_type(pos, fl, to);
            int pcm = piece_code(pos.board[from]);
            int a = pcm % 6;
            int mvv = 10 * v - a;
            int ch = capHist[pcm][to][v];
            if (promo_flag(fl)) {
                sc[i] = (promo_type(m) == QUEEN) ? 2500000 : -3000000;
            } else if (SEEV[v] >= SEEV[a] || see(pos, m) >= 0) {
                sc[i] = 2000000 + mvv * 1000 + ch;
            } else {
                sc[i] = -2000000 + mvv * 1000 + ch;
            }
        } else {
            if (m == ss[ply].killer[0]) sc[i] = 1500000;
            else if (m == ss[ply].killer[1]) sc[i] = 1490000;
            else if (m == counter) sc[i] = 1400000;
            else {
                int pcm = piece_code(pos.board[from]);
                int h = histTab[us][from][to];
                if (prevPc != PC_NONE) h += contHist[prevPc][prevTo][pcm][to];
                if (prev2Pc != PC_NONE) h += contHist[prev2Pc][prev2To][pcm][to] / 2;
                hs[i] = h;
                sc[i] = h;
            }
        }
    }

    int best = -INF, origAlpha = alpha, legal = 0;
    Move bestMove = MOVE_NONE;
    Move quiets[64];
    int nq = 0;
    Move caps[32];
    int nc = 0;

    for (int i = 0; i < n; i++) {
        int bi = i;
        for (int j = i + 1; j < n; j++) if (sc[j] > sc[bi]) bi = j;
        std::swap(mv[i], mv[bi]);
        std::swap(sc[i], sc[bi]);
        std::swap(hs[i], hs[bi]);
        Move m = mv[i];
        int fl = move_flag(m);
        Square from = from_sq(m), to = to_sq(m);
        if (m == excluded) continue;
        if (!is_legal(pos, m)) continue;
        legal++;
        bool quiet = quiet_flag(fl);
        bool givesCheck = move_gives_check(pos, m);
        int pcm = piece_code(pos.board[from]);

        if (!pv && !inCheck && best > -MATE_BOUND && legal > 1) {
            if (quiet && !givesCheck) {
                int lmpLimit = (T.lmpBase + (depth * depth * T.lmpMul) / 4) / (improving ? 1 : 2);
                if (depth <= 8 && legal > lmpLimit) continue;
                if (depth <= 6 && ev + 90 + 100 * depth <= alpha) continue;
                if (depth <= 3 && hs[i] < -3000 * depth) continue;
            }
            if (depth <= 6 && !promo_flag(fl)) {
                int thr = quiet ? -50 * depth : -90 * depth;
                if (see(pos, m) < thr) continue;
            }
        }

        // singular extension + multicut
        int ext = 0;
        if (excluded == MOVE_NONE && ply > 0 && depth >= 8 && m == ttMove && ttDepth >= depth - 3 && (ttBound & BOUND_LOWER) &&
            std::abs(ttScore) < MATE_BOUND) {
            int sBeta = ttScore - 2 * depth;
            int s = search(pos, (depth - 1) / 2, sBeta - 1, sBeta, ply, false, cutNode, m);
            if (stopped()) return 0;
            if (s < sBeta) {
                ext = 1;
                if (!pv && s < sBeta - 25) ext = 2;
            } else if (sBeta >= beta) {
                return sBeta;
            } else if (ttScore >= beta) {
                ext = -1;
            } else if (cutNode) {
                ext = -1;
            }
        }

        ss[ply].pc = pcm;
        ss[ply].to = to;
        ss[ply].move = m;
        int newDepth = depth - 1 + ext;
        uint64_t nodesBefore = nodesCount;
        do_move(pos, m);
        prefetch_tt(pos);
        int s;
        if (legal == 1) {
            s = -search(pos, newDepth, -beta, -alpha, ply + 1, pv, pv ? false : !cutNode, MOVE_NONE);
        } else {
            int r = 0;
            if (depth >= 3 && ply > 0 && legal >= (pv ? 4 : 3)) {
                r = lmrT[std::min(depth, 63)][std::min(legal, 63)];
                if (!quiet) r--;
                if (promo_flag(fl)) r = 0;
                if (!pv) r++;
                if (cutNode) r++;
                if (!improving && ply > 0) r++;
                if (givesCheck) r--;
                if (inCheck) r--;
                if (ttCapture && quiet) r++;
                if (m == ss[ply].killer[0] || m == ss[ply].killer[1]) r--;
                if (quiet) r -= std::max(-2, std::min(2, hs[i] / 6000));
                r = std::max(0, std::min(r, newDepth - 1));
            }
            if (r > 0) {
                s = -search(pos, newDepth - r, -alpha - 1, -alpha, ply + 1, false, true, MOVE_NONE);
                if (s > alpha) s = -search(pos, newDepth, -alpha - 1, -alpha, ply + 1, false, !cutNode, MOVE_NONE);
            } else {
                s = -search(pos, newDepth, -alpha - 1, -alpha, ply + 1, false, !cutNode, MOVE_NONE);
            }
            if (pv && s > alpha) s = -search(pos, newDepth, -beta, -alpha, ply + 1, true, false, MOVE_NONE);
        }
        undo_move(pos, m);
        if (stopped()) return 0;
        if (ply == 0) rootNodes[m & 4095] += nodesCount - nodesBefore;

        if (s > best) {
            best = s;
            if (s > alpha) {
                bestMove = m;
                alpha = s;
                if (pv) {
                    pvT[ply][ply] = m;
                    for (int j = ply + 1; j < pvLen[ply + 1]; j++) pvT[ply][j] = pvT[ply + 1][j];
                    pvLen[ply] = std::max(pvLen[ply + 1], ply + 1);
                }
                if (alpha >= beta) {
                    int bonus = std::min(2000, 4 * depth * depth + 120 * depth - 120);
                    if (quiet) {
                        if (ss[ply].killer[0] != m) {
                            ss[ply].killer[1] = ss[ply].killer[0];
                            ss[ply].killer[0] = m;
                        }
                        updH(histTab[us][from][to], bonus);
                        if (prevPc != PC_NONE) {
                            updH(contHist[prevPc][prevTo][pcm][to], bonus);
                            counterT[prevPc][prevTo] = m;
                        }
                        if (prev2Pc != PC_NONE) updH(contHist[prev2Pc][prev2To][pcm][to], bonus);
                        for (int j = 0; j < nq; j++) {
                            Move qm = quiets[j];
                            Square qf = from_sq(qm), qt = to_sq(qm);
                            int qpc = piece_code(pos.board[qf]);
                            updH(histTab[us][qf][qt], -bonus);
                            if (prevPc != PC_NONE) updH(contHist[prevPc][prevTo][qpc][qt], -bonus);
                            if (prev2Pc != PC_NONE) updH(contHist[prev2Pc][prev2To][qpc][qt], -bonus);
                        }
                    } else if (!promo_flag(fl)) {
                        updH(capHist[pcm][to][cap_type(pos, fl, to)], bonus);
                    }
                    for (int j = 0; j < nc; j++) {
                        Move cm = caps[j];
                        Square cf = from_sq(cm), ct = to_sq(cm);
                        int cfl = move_flag(cm);
                        int cpc = piece_code(pos.board[cf]);
                        updH(capHist[cpc][ct][cap_type(pos, cfl, ct)], -bonus);
                    }
                    break;
                }
            }
        }
        if (quiet && nq < 64) quiets[nq++] = m;
        else if (!quiet && !promo_flag(fl) && nc < 32) caps[nc++] = m;
    }

    if (legal == 0) return excluded != MOVE_NONE ? alpha : (inCheck ? -MATE + ply : 0);
    if (excluded == MOVE_NONE) {
        int bnd = (best >= beta) ? BOUND_LOWER : (best > origAlpha ? BOUND_EXACT : BOUND_UPPER);
        if (T.useTT) tt_store(pos, best, bestMove, depth, Bound(bnd), ply, rawEval);
        if (!inCheck && (bestMove == MOVE_NONE || quiet_flag(move_flag(bestMove))) && std::abs(best) < MATE_BOUND &&
            !(bnd == BOUND_LOWER && best <= staticEval) && !(bnd == BOUND_UPPER && best >= staticEval)) {
            int w = std::min(depth + 1, 16);
            int idxc = corr_index(pos);
            int e = corrTab[us][idxc];
            e = (e * (256 - w) + (rawEval == VALUE_NONE ? 0 : (best - rawEval) * 256) * w) / 256;
            corrTab[us][idxc] = int16_t(std::max(-8192, std::min(8192, e)));
        }
    }
    return best;
}

// ---------------------------------------------------------------------------------------------
// Root helpers
// ---------------------------------------------------------------------------------------------
Move fallback_best_move(const Position& pos) {
    Move moves[256];
    int n = 0;
    generate_legal_moves(pos, [&](Move m) { if (n < 256) moves[n++] = m; });
    return n > 0 ? moves[0] : MOVE_NONE;
}

bool is_legal_in(const Position& pos, Move m) {
    if (m == MOVE_NONE) return false;
    bool ok = false;
    generate_moves(pos, [&](Move mm) {
        if (!ok && mm == m && is_legal(pos, mm)) ok = true;
    }, false);
    return ok;
}

std::string score_str(int s) {
    if (std::abs(s) >= MATE_BOUND) {
        int m = (MATE - std::abs(s) + 1) / 2;
        return "mate " + std::to_string(s > 0 ? m : -m);
    }
    return "cp " + std::to_string(s);
}

// Iterative deepening for one search thread. The main thread (isMain) prints
// info lines and drives time management; helpers use Sonnet's depth skipping
// so different threads search different depths in the shared TT.
Move iterate(Position& pos, const std::vector<Move>& legalMoves, int maxDepth, bool isMain) {
    nodesCount = 0;
    gSelDepth = 0;
    tbHits = 0;
    ttHits = 0;
    publishNodes();

    // repetition keys from game history
    int nKeys = pos.keyHistoryCount;
    if (nKeys < 1) nKeys = 1;
    int copyN = std::min(nKeys, 900);
    for (int i = 0; i < copyN; i++) keysArr[i] = pos.keyHistory[nKeys - copyN + i];
    kbase = copyN - 1;

    for (int i = 0; i < MAX_PLY + 8; i++) {
        ss[i].killer[0] = ss[i].killer[1] = MOVE_NONE;
        ss[i].eval = VALUE_NONE;
        ss[i].pc = PC_NONE;
        ss[i].to = 0;
        ss[i].move = MOVE_NONE;
    }
    for (int i = 0; i < MAX_PLY + 2; i++) pvLen[i] = i;
    pvT[0][0] = MOVE_NONE;
    pvLen[0] = 0;

    Move best = legalMoves[0];
    int score = 0, prevScore = 0, stable = 0;

    for (int depth = 1; depth <= maxDepth; depth++) {
        if (!isMain) {
            int idx = (threadId - 1) % 20;
            if (((depth + SKIP_PHASE[idx]) / SKIP_SIZE[idx]) % 2) continue;
        }
        memset(rootNodes, 0, sizeof(rootNodes));
        uint64_t nodesAtStart = nodesCount;
        int alpha = -INF, beta = INF, delta = 16;
        if (depth >= 5) {
            alpha = std::max(-INF, score - delta);
            beta = std::min(INF, score + delta);
        }
        int sc = 0;
        while (true) {
            sc = search(pos, depth, alpha, beta, 0, true, false, MOVE_NONE);
            if (stopped()) break;
            if (sc <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-INF, sc - delta);
            } else if (sc >= beta) {
                beta = std::min(INF, sc + delta);
            } else {
                break;
            }
            delta += delta / 2;
            if (delta > 800) { alpha = -INF; beta = INF; }
        }
        if (stopped()) {
            Move pb = pvT[0][0];
            if (pb != MOVE_NONE && is_legal_in(pos, pb)) best = pb;
            break;
        }
        prevScore = score;
        score = sc;
        Move nb = pvT[0][0];
        bool changed = false;
        if (nb != MOVE_NONE) {
            changed = (depth > 1 && nb != best);
            if (nb == best) stable++;
            else stable = 0;
            best = nb;
        }
        if (!isMain) continue;
        publishNodes();
        int64_t el = elapsed();
        uint64_t tn = totalNodes();
        uint64_t nps = el > 0 ? tn * 1000 / uint64_t(el) : tn;
        printf("info depth %d seldepth %lld multipv 1 score %s nodes %llu nps %llu hashfull %d tbhits %llu time %lld pv",
               depth, (long long)gSelDepth, score_str(score).c_str(),
               (unsigned long long)tn, (unsigned long long)nps, hashfull(),
               (unsigned long long)tbHits, (long long)el);
        for (int i = 0; i < pvLen[0]; i++) printf(" %s", move_to_str(pvT[0][i]).c_str());
        printf("\n");
        fflush(stdout);

        if (timeLimited.load(std::memory_order_relaxed)) {
            int64_t used = elapsed();
            double f = 1.0;
            if (stable >= 8) f *= 0.60; else if (stable >= 5) f *= 0.75; else if (stable >= 3) f *= 0.90;
            if (depth >= 6) {
                if (changed) f *= 1.4;
                int drop = prevScore - score;
                if (drop >= 15) f *= 1.0 + std::min(drop, 150) / 100.0;
                uint64_t iterNodes = nodesAtStart <= nodesCount ? nodesCount - nodesAtStart : 0;
                if (iterNodes > 0) {
                    double frac = double(rootNodes[best & 4095]) / double(iterNodes);
                    if (frac >= 0.90) f *= 0.75; else if (frac >= 0.80) f *= 0.90; else if (frac < 0.40) f *= 1.15;
                }
            }
            f = std::max(0.3, std::min(f, 3.0));
            if (used >= double(softLimitMs) * f) break;
            if (legalMoves.size() == 1 && used >= double(softLimitMs) * 0.05 && depth >= 6) break;
            if (std::abs(score) >= MATE_BOUND && depth >= 8) break;
        }
    }
    publishNodes();
    return best;
}

// ---------------------------------------------------------------------------------------------
// Persistent helper pool
// ---------------------------------------------------------------------------------------------
// Spawning fresh std::threads for every timed search cost several milliseconds
// per move under match load (thread creation + scheduling latency), a sizable
// share of a 1+0.01s budget. Helpers now live for the whole process and wake
// from a condition variable instead.
std::mutex* poolMutex = nullptr;
struct HelperSlot {
    std::mutex m;
    std::condition_variable cv;
    uint64_t gen = 0;
};
HelperSlot* helperSlots = nullptr;
struct PoolJob {
    std::atomic<int> done{0};
    Position* pos = nullptr;
    const std::vector<Move>* legal = nullptr;
    int maxDepth = 0;
};
PoolJob poolJob;

void helperLoop(int id) {
    threadId = id;
    HelperSlot& slot = helperSlots[id];
    uint64_t seen = 0;
    std::unique_lock<std::mutex> lk(slot.m);
    while (true) {
        slot.cv.wait(lk, [&]() { return slot.gen != seen; });
        seen = slot.gen;
        lk.unlock();
        Position hp;
        hp.copy_from(*poolJob.pos);
        iterate(hp, *poolJob.legal, poolJob.maxDepth, false);
        poolJob.done.fetch_add(1, std::memory_order_release);
        lk.lock();
    }
}

void wakeHelpers(Position* src, const std::vector<Move>* legal, int maxDepth, int nThreads) {
    if (!poolMutex) {
        poolMutex = new std::mutex();
        helperSlots = new HelperSlot[MAX_THREADS]();
        for (int i = 1; i < MAX_THREADS; i++) std::thread(helperLoop, i).detach();
    }
    {
        std::lock_guard<std::mutex> lk(*poolMutex);
        poolJob.pos = src;
        poolJob.legal = legal;
        poolJob.maxDepth = maxDepth;
        poolJob.done.store(0, std::memory_order_relaxed);
        // Wake only the helpers used by this search: notify_all on 15 waiters
        // caused a thundering herd under match load.
        for (int i = 1; i < nThreads; i++) {
            std::lock_guard<std::mutex> sl(helperSlots[i].m);
            helperSlots[i].gen++;
        }
    }
    for (int i = 1; i < nThreads; i++) helperSlots[i].cv.notify_one();
}

void waitHelpers(int nThreads) {
    int need = nThreads - 1;
    while (poolJob.done.load(std::memory_order_acquire) < need) std::this_thread::yield();
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------

void init(unsigned long long seed) {
    (void)seed;
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++)
            lmrT[d][m] = (d == 0 || m == 0) ? 0 : int(0.77 + std::log(double(d)) * std::log(double(m)) / 2.36);
    set_hash(256);
}

void set_hash(int mb) {
    if (mb < 1) mb = 1;
    if (mb > 65536) mb = 65536;
    tt_resize_internal(mb);
}

void clear_hash() {
    std::fill(TT.begin(), TT.end(), TTBucket{});
    TTGen = 1;
    for (int i = 0; i < MAX_THREADS; i++) {
        memset(TS[i].histTab_, 0, sizeof(TS[i].histTab_));
        memset(TS[i].contHist_, 0, sizeof(TS[i].contHist_));
        memset(TS[i].capHist_, 0, sizeof(TS[i].capHist_));
        memset(TS[i].counterT_, 0, sizeof(TS[i].counterT_));
        memset(TS[i].corrTab_, 0, sizeof(TS[i].corrTab_));
    }
}

int hashfull() {
    int cnt = 0;
    int N = int(std::min<size_t>(250, TTMask + 1));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < 4; j++) {
            uint64_t dt = __atomic_load_n(&TT[i].e[j].data, __ATOMIC_RELAXED);
            if (dt && (((dt >> 56) >> 2) & 63) == uint64_t(TTAge & 63)) cnt++;
        }
    return cnt * 1000 / (N * 4);
}

struct TunableEntry { const char* n; int* p; };
static TunableEntry* tunable_table(int& n) {
    static TunableEntry tab[] = {
        {"LmrBase", &T.lmrBase}, {"LmrDiv", &T.lmrDiv}, {"LmrMinDepth", &T.lmrMinDepth}, {"LmrPvAdj", &T.lmrPvAdj},
        {"LmpDepth", &T.lmpDepth}, {"LmpBase", &T.lmpBase}, {"LmpMul", &T.lmpMul},
        {"FutPruneDepth", &T.futPruneDepth}, {"FutPruneMargin", &T.futPruneMargin},
        {"RfpMargin", &T.rfpMargin}, {"RfpDiv", &T.rfpDiv}, {"RfpDepth", &T.rfpDepth},
        {"NullMinDepth", &T.nullMinDepth}, {"NullBase", &T.nullBase}, {"NullDiv", &T.nullDiv}, {"NullMargin", &T.nullMargin},
        {"SeeQuietDepth", &T.seeQuietDepth}, {"SeeQuietMargin", &T.seeQuietMargin},
        {"SeeCapDepth", &T.seeCapDepth}, {"SeeCapMargin", &T.seeCapMargin},
        {"QFMargin", &T.qfMargin}, {"DeltaMargin", &T.deltaMargin}, {"CheckExt", &T.checkExt},
        {"AspMargin", &T.aspMargin}, {"IidDepth", &T.iidDepth}, {"HistMax", &T.histMax},
        {"HistBonusDepth", &T.histBonusDepth}, {"HistBonusOffset", &T.histBonusOffset},
        {"UseTT", &T.useTT}, {"UseQTT", &T.useQTT}, {"HardTimeFrac", &T.hardTimeFrac}, {"MoveOverhead", &T.moveOverhead},
        {"TimeMtg", &T.timeMtg},
        {"CorrHist", &T.corrHist},
        {"QdcDepth", &T.qdcDepth}, {"QdcMargin", &T.qdcMargin}, {"ProbCutDepth", &T.probCutDepth}, {"ProbCutMargin", &T.probCutMargin},
    };
    n = int(sizeof(tab) / sizeof(tab[0]));
    return tab;
}

void set_option(const std::string& name, int value) {
    if (name == "Hash") { set_hash(value); return; }
    if (name == "Threads") { T.threads = std::max(1, std::min(MAX_THREADS, value)); return; }
    int n = 0;
    TunableEntry* tab = tunable_table(n);
    for (int i = 0; i < n; i++)
        if (name == tab[i].n) { *tab[i].p = value; return; }
}

std::string option_list() {
    std::ostringstream os;
    os << "name Hash type spin default 256 min 1 max 65536\n";
    os << "name Threads type spin default " << T.threads << " min 1 max " << MAX_THREADS << "\n";
    os << "name Move Overhead type spin default " << T.moveOverhead << " min 0 max 5000\n";
    os << "name Ponder type check default false\n";
    os << "name Clear Hash type button\n";
    int n = 0;
    TunableEntry* tab = tunable_table(n);
    for (int i = 0; i < n; i++)
        os << "name " << tab[i].n << " type spin default " << *tab[i].p << " min -1000000 max 1000000\n";
    return os.str();
}

void stop() {
    std::lock_guard<std::mutex> lk(searchStateMutex);
    stopFlag.store(true);
    stopSearch.store(true);
}

// The GUI confirmed our predicted opponent move. Continue the running ponder
// search as a normal timed search. If the pondered search has already used the
// move's time budget while the opponent was thinking, play immediately.
void ponderhit() {
    std::lock_guard<std::mutex> lk(searchStateMutex);
    if (!ponderActive) return;
    ponderActive = false;
    if (elapsed() >= softLimitMs) stopSearch.store(true, std::memory_order_relaxed);
    timeLimited.store(true, std::memory_order_release);
}

uint64_t start_generation() {
    return goGeneration.load(std::memory_order_acquire);
}

void wait_started(uint64_t previousGeneration) {
    while (goGeneration.load(std::memory_order_acquire) == previousGeneration)
        std::this_thread::yield();
}

Move go(Position& pos, const Limits& limits) {
    int64_t myClockMs = -1;
    {
        std::lock_guard<std::mutex> lk(searchStateMutex);
        startTime = Clock::now();
        stopFlag.store(false);
        stopSearch.store(false);
        nodesLimited = limits.nodes > 0;
        nodeLimit = limits.nodes;
        timeLimited.store(false, std::memory_order_relaxed);
        softLimitMs = INT64_MAX;
        hardLimitMs = INT64_MAX;

        // Time management (ported from Sonnet 5.5)
        if (limits.movetime > 0) {
            int64_t m = std::max<int64_t>(1, int64_t(limits.movetime) - T.moveOverhead);
            softLimitMs = hardLimitMs = m;
            timeLimited.store(true, std::memory_order_relaxed);
        } else if (limits.hasClock) {
            int64_t myTime = (pos.side == WHITE) ? limits.wtime : limits.btime;
            myClockMs = myTime;
            int64_t myInc = (pos.side == WHITE) ? limits.winc : limits.binc;
            int64_t avail = std::max<int64_t>(1, myTime - T.moveOverhead);
            double movesLeft = limits.movestogo > 0 ? std::min(limits.movestogo, 50) + 0.5
                                                   : std::max(22.0, 40.0 - (pos.gamePly / 2 + 1) * 0.35);
            double soft = double(avail) / movesLeft + double(myInc) * 0.8;
            soft = std::min(soft, double(avail) * 0.45);
            double hard = std::min(soft * 4.5, double(avail) * 0.70);
            if (limits.movestogo == 1) {
                soft = std::min(soft, double(avail) * 0.6);
                hard = double(avail) * 0.85;
            }
            softLimitMs = std::max<int64_t>(1, int64_t(soft));
            hardLimitMs = std::max<int64_t>(softLimitMs, int64_t(hard));
            timeLimited.store(true, std::memory_order_relaxed);
        }
        if (limits.infinite || limits.ponder) timeLimited.store(false, std::memory_order_relaxed);
        ponderActive = limits.ponder;
        goGeneration.fetch_add(1, std::memory_order_release);
    }

    int maxDepth = limits.depth > 0 ? limits.depth : 100;
    if (maxDepth > MAX_PLY - 8) maxDepth = MAX_PLY - 8;

    // legal root moves
    std::vector<Move> legalMoves;
    generate_moves(pos, [&](Move m) {
        if (is_legal(pos, m)) legalMoves.push_back(m);
    }, false);
    if (legalMoves.empty()) {
        printf("bestmove 0000\n");
        fflush(stdout);
        return MOVE_NONE;
    }

    tt_new_generation();

    // Helpers only run on real timed/clock searches: fixed depth and node
    // searches stay single-threaded so bench, tests and node limits are exact.
    int nThreads = 1;
    if (T.threads > 1 && limits.depth == 0 && limits.nodes == 0)
        nThreads = std::max(1, std::min(T.threads, MAX_THREADS));
    // Low on the clock: skip helper threads. Waking helpers costs scheduling
    // latency under CPU contention, which pushes low-clock moves past the limit.
    if (myClockMs >= 0 && myClockMs < int64_t(T.moveOverhead)) nThreads = 1;
    activeThreads = nThreads;
    for (int i = 0; i < MAX_THREADS; i++) __atomic_store_n(&publishedNodes[i], uint64_t(0), __ATOMIC_RELAXED);

    // Main thread searches its own copy; helpers copy from the untouched input
    // position so no thread mutates state another thread is reading.
    Position root;
    root.copy_from(pos);

    // Wake the persistent helpers; each copies the untouched input position so
    // no thread mutates state another thread is reading.
    if (nThreads > 1) wakeHelpers(&pos, &legalMoves, maxDepth, nThreads);
    threadId = 0;
    Move best = iterate(root, legalMoves, maxDepth, true);
    stopSearch.store(true, std::memory_order_relaxed);
    if (nThreads > 1) waitHelpers(nThreads);
    activeThreads = 1;

    if (best == MOVE_NONE) best = fallback_best_move(pos);

    Move ponderMove = MOVE_NONE;
    if (pvLen[0] >= 2 && pvT[0][0] == best) ponderMove = pvT[0][1];
    if (best != MOVE_NONE) {
        do_move(root, best);
        if (ponderMove == MOVE_NONE || !is_legal_in(root, ponderMove)) {
            ponderMove = MOVE_NONE;
            if (T.useTT) {
                bool found = false;
                TTEntry* e = tt_probe(root, found);
                if (found && e->move != MOVE_NONE && is_legal_in(root, e->move)) ponderMove = e->move;
            }
        }
        undo_move(root, best);
    } else ponderMove = MOVE_NONE;

    printf("bestmove %s", move_to_str(best).c_str());
    if (ponderMove != MOVE_NONE) printf(" ponder %s", move_to_str(ponderMove).c_str());
    printf("\n");
    fflush(stdout);
    {
        std::lock_guard<std::mutex> lk(searchStateMutex);
        ponderActive = false;
    }
    return best;
}

} // namespace Search
