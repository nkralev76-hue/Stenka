// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nikolay Kralev
// UCI front end for Stenka.
#include "bitboard.h"
#include "position.h"
#include "eval.h"
#include "nnue.h"
#include "search.h"
#include "see.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

std::string move_to_str(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s;
    Square f = from_sq(m), t = to_sq(m);
    s += char('a' + file_of(f));
    s += char('1' + rank_of(f));
    s += char('a' + file_of(t));
    s += char('1' + rank_of(t));
    if (is_promo(m)) s += "nbrq"[int(promo_type(m)) - KNIGHT];
    return s;
}

static Move str_to_move(const Position& pos, const std::string& s) {
    if (s.size() < 4) return MOVE_NONE;
    int f = (s[0] - 'a') + 8 * (s[1] - '1');
    int t = (s[2] - 'a') + 8 * (s[3] - '1');
    Move found = MOVE_NONE;
    generate_legal_moves(pos, [&](Move m) {
        if (from_sq(m) == f && to_sq(m) == t) {
            if (s.size() >= 5 && is_promo(m)) {
                if (promo_type(m) == QUEEN) found = m;
                else if (s[4] == "nbrq"[int(promo_type(m)) - KNIGHT]) found = m;
            } else if (!is_promo(m)) {
                found = m;
            }
        }
    });
    return found;
}

static uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    uint64_t nodes = 0;
    std::vector<Move> moves;
    generate_legal_moves(pos, [&](Move m) { moves.push_back(m); });
    if (depth == 1) return moves.size();
    for (Move m : moves) {
        do_move(pos, m);
        nodes += perft(pos, depth - 1);
        undo_move(pos, m);
    }
    return nodes;
}
static std::string startFen() { return "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"; }

static void set_position(const std::string& cmd, Position& pos) {
    std::vector<std::string> tokens;
    { std::istringstream s3(cmd); std::string t; while (s3 >> t) tokens.push_back(t); }
    size_t i = 1;
    std::string fen;
    if (i < tokens.size() && tokens[i] == "startpos") {
        fen = startFen();
        i++;
    } else if (i < tokens.size() && tokens[i] == "fen") {
        for (i = i + 1; i < tokens.size() && tokens[i] != "moves"; i++) fen += tokens[i] + " ";
        if (i < tokens.size() && tokens[i] == "moves") i++;
    } else {
        fen = startFen();
    }
    if (!set_fen(pos, fen)) {
        fprintf(stderr, "invalid fen: %s\n", fen.c_str());
        set_fen(pos, startFen());
        return;
    }
    for (; i < tokens.size(); i++) {
        if (tokens[i] == "moves") continue;
        Move m = str_to_move(pos, tokens[i]);
        if (m == MOVE_NONE) { fprintf(stderr, "illegal move in position: %s (fen %s)\n", tokens[i].c_str(), fen.c_str()); break; }
        do_move(pos, m);
    }
}

static void print_board(const Position& pos) {
    static const char pieceChars[] = ".PNBRQK..pnbrqk";
    for (int r = 7; r >= 0; r--) {
        printf(" %d ", r + 1);
        for (int f = 0; f < 8; f++) {
            Piece p = pos.board[make_sq(f, r)];
            printf("%c ", pieceChars[p]);
        }
        printf("\n");
    }
    printf("   a b c d e f g h\n");
    printf("FEN: %s\n", fen_of(pos).c_str());
}

int main(int argc, char** argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
#endif
    init_bitboards();
    init_position();
    Eval::init();
    Search::init(0x1234567);

    Position pos;
    set_fen(pos, startFen());

    // command-line modes
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "perft" && i + 1 < argc) {
            int d = atoi(argv[i + 1]);
            bool wasTracking = NNUE::tracking();
            NNUE::set_tracking(false);
            uint64_t n = perft(pos, d);
            NNUE::set_tracking(wasTracking);
            printf("perft %d = %llu\n", d, (unsigned long long)n);
            return 0;
        }
        if (a == "bench") {
            int depth = i + 1 < argc ? atoi(argv[i + 1]) : 12;
            Search::Limits lim;
            lim.depth = depth;
            uint64_t total = 0;
            struct { const char* fen; const char* best; } posList[] = {
                {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "0123456789"},
                {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", ""},
                {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", ""},
                {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", ""},
                {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", ""},
                {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", ""},
            };
            (void)posList;
            Search::clear_hash();
            for (auto& p : posList) {
                set_fen(pos, p.fen);
                // run search with output suppressed by redirecting? simply call go
                printf("Position: %s\n", p.fen);
                Search::go(pos, lim);
            }
            return 0;
        }
    }

    std::thread worker;
    std::atomic<bool> searching{false};

    auto joinWorker = [&]() {
        if (worker.joinable()) worker.join();
        searching.store(false);
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "uci") {
            printf("id name Stenka\n");
            printf("id author Nikolay Kralev\n");
            printf("id engine HCE\n");
            std::istringstream ol(Search::option_list());
            std::string l;
            while (std::getline(ol, l)) {
                if (l.empty()) continue;
                printf("option %s\n", l.c_str());
            }
            printf("option name UseNNUE type check default %s\n", Eval::nnue_enabled() ? "true" : "false");
            printf("option name NNUEFile type string default <empty>\n");
            printf("uciok\n");
            fflush(stdout);
        } else if (cmd == "isready") {
            printf("readyok\n");
            fflush(stdout);
        } else if (cmd == "ucinewgame") {
            joinWorker();
            Search::clear_hash();
        } else if (cmd == "setoption") {
            std::string word, name, value;
            ss >> word; // name
            auto trim = [](std::string& s) {
                while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
                while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
            };
            // parse: setoption name <name> [value <value>]
            size_t npos = line.find("name");
            std::string rest = npos != std::string::npos ? line.substr(npos + 4) : std::string();
            size_t vpos = rest.find(" value ");
            if (vpos != std::string::npos) {
                name = rest.substr(0, vpos);
                value = rest.substr(vpos + 7);
                trim(name);
                trim(value);
            } else {
                name = rest;
                trim(name);
                value = "true";
            }
            if (name == "Clear Hash") {
                joinWorker();
                Search::clear_hash();
            } else if (name == "Hash") {
                joinWorker();
                Search::set_hash(atoi(value.c_str()));
            } else if (name == "Move Overhead") {
                Search::set_option("MoveOverhead", atoi(value.c_str()));
            } else if (name == "Ponder") {
                // Pondering is driven by the go ponder / ponderhit commands; the
                // option only tells GUIs that the engine supports it.
            } else if (name == "Threads") {
                Search::set_option("Threads", atoi(value.c_str()));
            } else if (name == "UseNNUE") {
                bool on = (value == "true" || value == "1");
                Eval::set_use_nnue(on);
                if (on && NNUE::loaded()) NNUE::refresh(pos.nnueAcc, pos.board);
            } else if (name == "NNUEFile") {
                joinWorker();
                if (value == "<empty>") value.clear();
                if (!value.empty()) {
                    if (NNUE::load_file(value.c_str())) {
                        NNUE::refresh(pos.nnueAcc, pos.board);
                        printf("info string NNUE loaded from %s (%s, %s, 768->%d, %d output bucket%s, %d king bucket%s, clamp %d)\n",
                               NNUE::source(), NNUE::absolute() ? "absolute" : "residual",
                               NNUE::snc() ? "screlu-snc" : NNUE::screlu() ? "screlu" : "relu",
                               NNUE::hidden(),
                               NNUE::output_buckets(), NNUE::output_buckets() > 1 ? "s" : "",
                               NNUE::king_buckets(), NNUE::king_buckets() > 1 ? "s" : "", NNUE::residual_clamp());
                    } else {
                        printf("info string NNUE load failed: %s\n", value.c_str());
                    }
                    fflush(stdout);
                }
            } else {
                // try search tunables, then eval tunables
                if (value == "true" || value == "false") {
                    Search::set_option(name, value == "true");
                } else {
                    Search::set_option(name, atoi(value.c_str()));
                    Eval::set_param(name, atoi(value.c_str()));
                }
            }
        } else if (cmd == "position") {
            joinWorker();
            set_position(line, pos);
        } else if (cmd == "go") {
            joinWorker();
            Search::Limits lim;
            std::string tok;
            while (ss >> tok) {
                if (tok == "infinite") lim.infinite = true;
                else if (tok == "ponder") lim.ponder = true;
                else if (tok == "wtime") { ss >> lim.wtime; lim.hasClock = true; }
                else if (tok == "btime") { ss >> lim.btime; lim.hasClock = true; }
                else if (tok == "winc") ss >> lim.winc;
                else if (tok == "binc") ss >> lim.binc;
                else if (tok == "movestogo") ss >> lim.movestogo;
                else if (tok == "movetime") { ss >> lim.movetime; }
                else if (tok == "depth") ss >> lim.depth;
                else if (tok == "nodes") { ss >> lim.nodes; }
            }
            // Timed/depth searches block the main thread directly: spawning a
            // worker only to join it immediately added scheduler latency on a
            // low clock, which caused time forfeits. Only infinite/ponder
            // searches need a background thread so "stop" can be read.
            if (!lim.infinite && !lim.ponder) {
                Search::go(pos, lim);
            } else {
                auto localPos = std::make_shared<Position>();
                localPos->copy_from(pos);
                searching.store(true);
                uint64_t gen = Search::start_generation();
                worker = std::thread([localPos, lim]() {
                    Search::go(*localPos, lim);
                });
                // Make sure go() has initialized startTime, stop flags and the
                // ponder state before the next command (ponderhit/stop) is read.
                Search::wait_started(gen);
            }
        } else if (cmd == "stop") {
            Search::stop();
            joinWorker();
        } else if (cmd == "ponderhit") {
            // Convert the running ponder search into a normal timed search.
            // The worker keeps running and prints bestmove when its time is up
            // (or immediately if the pondered search already met its budget).
            Search::ponderhit();
        } else if (cmd == "quit") {
            Search::stop();
            joinWorker();
            break;
        } else if (cmd == "d") {
            print_board(pos);
            fflush(stdout);
        } else if (cmd == "eval") {
            int mg, eg, phase;
            Eval::evaluate_white(pos, &mg, &eg, &phase);
            printf("eval stm %d | white mg %d eg %d phase %d\n", Eval::evaluate(pos), mg, eg, phase);
            if (NNUE::loaded())
                printf("nnue raw %d enabled %d\n", NNUE::output(pos.nnueAcc, pos.side, popcount(pos.occupied())), (int)Eval::nnue_enabled());
            fflush(stdout);
        } else if (cmd == "perft") {
            int d;
            ss >> d;
            bool wasTracking = NNUE::tracking();
            NNUE::set_tracking(false);
            uint64_t n = perft(pos, d);
            NNUE::set_tracking(wasTracking);
            printf("perft %d = %llu\n", d, (unsigned long long)n);
            fflush(stdout);
        } else if (cmd == "divide") {
            std::vector<Move> moves;
            generate_legal_moves(pos, [&](Move m) { moves.push_back(m); });
            printf("legal moves: %d\n", (int)moves.size());
            for (Move m : moves) printf("%s ", move_to_str(m).c_str());
            printf("\n");
            fflush(stdout);
        } else if (cmd == "printparams") {
            Eval::print_params();
            fflush(stdout);
        }
    }
    Search::stop();
    joinWorker();
    return 0;
}
