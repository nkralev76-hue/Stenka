// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// Static exchange evaluation.
#pragma once
#include "position.h"

int see(const Position& pos, Move m);
bool see_ge(const Position& pos, Move m, int threshold);
