// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Search (negamax, PVS, alpha-beta, quiescence) for Stenka.
#pragma once
#include "position.h"
#include <atomic>
#include <string>
#include <vector>

constexpr int MAX_PLY = 128;
constexpr int INF = 32000;
constexpr int MATE = 30000;
constexpr int MATE_IN_MAX_PLY = MATE - MAX_PLY;

namespace Search {

struct Limits {
    bool infinite = false;
    bool ponder = false;
    int wtime = 0, btime = 0, winc = 0, binc = 0;
    int movestogo = 0;
    int movetime = 0;
    int depth = 0;
    uint64_t nodes = 0;
    bool hasClock = false;
};

struct Stats {
    uint64_t nodes = 0;
    uint64_t qnodes = 0;
    int seldepth = 0;
    int depth = 0;
    Move pv[64];
    int pvLen = 0;
    int score = 0;
    bool stopped = false;
};

void init(unsigned long long seed);
void set_hash(int mb);
void clear_hash();
int hashfull();
void set_option(const std::string& name, int value);
std::string option_list();

// Search synchronously (blocking) and return the best move. Information is printed to stdout.
Move go(Position& pos, const Limits& limits);

void stop();
void ponderhit();

// Generation counter used by the UCI layer to wait until an asynchronous
// (infinite/ponder) search has finished initializing before reading more input.
uint64_t start_generation();
void wait_started(uint64_t previousGeneration);

// Tunables
struct Tunables {
    int lmrBase = 75;       // percent of base LMR (log(d)*log(m)/2.25)
    int lmrDiv = 225;       // divisor*100
    int lmrMinDepth = 3;
    int lmrQuietAdj = 0;
    int lmrPvAdj = 100;     // percent reduction on PV nodes
    int lmpDepth = 4;
    int lmpBase = 3;
    int lmpMul = 4;
    int futPruneDepth = 5;
    int futPruneMargin = 110;
    int rfpMargin = 90;
    int rfpDiv = 60;
    int rfpDepth = 8;
    int nullMinDepth = 3;
    int nullBase = 4;
    int nullDiv = 4;
    int nullMargin = 0;
    int seeQuietDepth = 8;
    int seeQuietMargin = 70;
    int seeCapDepth = 6;
    int seeCapMargin = 120;
    int qfMargin = 160;
    int deltaMargin = 200;
    int checkExt = 3;        // extend checks when remaining depth <= this
    int aspMargin = 16;
    int iidDepth = 6;
    int histMax = 16384;
    int histBonusBase = 400;
    int histBonusDepth = 300;
    int histBonusOffset = 250;
    int useTT = 1;
    int useQTT = 1;
    int hardTimeFrac = 35; // percent of remaining time cap for hard limit
    int moveOverhead = 100;
    int timeMtg = 28;      // expected moves to go when allocating clock time (28 beat 40 by ~+13 Elo in 400 games)
    int corrHist = 0;
    int qdcDepth = 8;
    int qdcMargin = 80;
    int probCutDepth = 5;   // ProbCut at depth >= 5 (tested: +18 Elo in 400 games)
    int probCutMargin = 200;
    int threads = 3;
};
extern Tunables T;

} // namespace Search
