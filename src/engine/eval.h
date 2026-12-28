// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Hand-crafted evaluation (HCE) for Stenka.
#pragma once
#include "position.h"
#include <string>

namespace Eval {

// PeSTO-style piece values and tables (published reference tables).
extern const int MgValue[7];
extern const int EgValue[7];
extern const int PieceValue[7];

void init();

// NNUE (embedded 768->256 network; residual correction on top of the HCE eval).
bool nnue_loaded();
bool nnue_enabled();
void set_use_nnue(bool on);

// White-relative evaluation (midgame / endgame split).
int evaluate_white(const Position& pos, int* mgOut = nullptr, int* egOut = nullptr, int* phaseOut = nullptr);

// Side-to-move relative score in centipawns.
int evaluate(const Position& pos);

// Set a named parameter (for tuning); returns false if unknown.
bool set_param(const std::string& name, int value);
void print_params();

// Accumulated/tunable parameters
extern int BishopPairMg, BishopPairEg;
extern int PawnIsolatedMg, PawnIsolatedEg;
extern int PawnDoubledMg, PawnDoubledEg;
extern int PawnBackwardMg, PawnBackwardEg;
extern int PassedRankMg[8], PassedRankEg[8];
extern int PassedFilePenalty;
extern int RookOpenMg, RookOpenEg;
extern int RookSemiMg, RookSemiEg;
extern int RookOn7thMg, RookOn7thEg;
extern int KnightOutpostMg, KnightOutpostEg;
extern int KnightMobilityMg, KnightMobilityEg;
extern int BishopMobilityMg, BishopMobilityEg;
extern int RookMobilityMg, RookMobilityEg;
extern int QueenMobilityMg, QueenMobilityEg;
extern int ShieldMg, ShieldEg;
extern int StormMg, StormEg;
extern int KingOpenFileMg;
extern int KingSemiOpenFileMg;
extern int Tempo;
extern int KingAttackerMg, KingAttackerEg;
extern int PawnTensionMg;
extern int PawnThreatMinorMg, PawnThreatMinorEg;
extern int PawnThreatRookMg, PawnThreatRookEg;
extern int PawnThreatQueenMg, PawnThreatQueenEg;
extern int MinorThreatRookMg, MinorThreatRookEg;
extern int MinorThreatQueenMg, MinorThreatQueenEg;
extern int RookThreatQueenMg, RookThreatQueenEg;
extern int RookThreatMinorMg, RookThreatMinorEg;
extern int RookQueenMg, RookQueenEg;
extern int MinorBehindPawnMg;
extern int SpaceMg, SpaceEg;
extern int EndgameScale;

} // namespace Eval
