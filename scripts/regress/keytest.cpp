#include "bitboard.h"
#include "position.h"
#include <cstdio>
#include <vector>
#include <random>

extern Key ZobPiece[16][64], ZobCastling[16], ZobSide, ZobEp[8];

static Key recompute(const Position& pos) {
    Key k = 0;
    for (int s = 0; s < 64; s++)
        if (pos.board[s] != NO_PIECE) k ^= ZobPiece[pos.board[s]][s];
    k ^= ZobCastling[pos.castling];
    if (pos.ep != SQ_NONE) k ^= ZobEp[file_of(pos.ep)];
    if (pos.side == BLACK) k ^= ZobSide;
    return k;
}

static Key recompute_pawn(const Position& pos) {
    Key k = 0;
    for (int s = 0; s < 64; s++)
        if (pos.board[s] != NO_PIECE && type_of(pos.board[s]) == PAWN)
            k ^= ZobPiece[pos.board[s]][s];
    return k;
}

static int check(const Position& pos, const char* where, int game, int ply) {
    if (recompute(pos) != pos.key) {
        printf("KEY MISMATCH %s game=%d ply=%d stored=%llx computed=%llx fen=%s\n",
               where, game, ply, (unsigned long long)pos.key,
               (unsigned long long)recompute(pos), fen_of(pos).c_str());
        return 1;
    }
    if (recompute_pawn(pos) != pos.pawnKey) {
        printf("PAWNKEY MISMATCH %s game=%d ply=%d stored=%llx computed=%llx fen=%s\n",
               where, game, ply, (unsigned long long)pos.pawnKey,
               (unsigned long long)recompute_pawn(pos), fen_of(pos).c_str());
        return 1;
    }
    return 0;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    init_bitboards();
    init_position();

    const char* fens[] = {
        "4r2k/pp4p1/7p/2Q5/q2B4/2P5/P4PPP/4R1K1 w - - 1 15",
        // promotion-heavy: both sides have pawns one step from promoting, plus pieces
        "k1n1n3/P1P1P3/8/8/8/8/p1p1p3/1N1N2K1 w - - 0 1",
        // promotion with captures on the 8th rank
        "r1bqkbnr/2P3P1/8/8/8/8/1p4p1/R1BQKBNR w - - 0 1"
    };

    std::mt19937 rng(12345);
    int mismatches = 0;
    for (const char* fen : fens) {
        printf("testing fen: %s\n", fen);
        int totalPromos = 0;
        for (int game = 0; game < 200; game++) {
            Position pos;
            set_fen(pos, fen);
            int promos = 0;
            for (int ply = 0; ply < 120; ply++) {
                std::vector<Move> moves;
                generate_legal_moves(pos, [&](Move m) { moves.push_back(m); });
                if (moves.empty()) break;
                if (check(pos, "before", game, ply)) {
                    if (++mismatches > 10) return 1;
                }
                Position copy = pos;
                Move m = moves[rng() % moves.size()];
                if (move_flag(m) == MF_PROMO || move_flag(m) == MF_PROMO_CAP) promos++;
                do_move(pos, m);
                if (check(pos, "after", game, ply)) {
                    if (++mismatches > 10) return 1;
                }
                undo_move(pos, m);
                if (pos.key != copy.key || pos.side != copy.side || pos.ep != copy.ep ||
                    pos.castling != copy.castling || pos.halfmove != copy.halfmove ||
                    pos.pawnKey != copy.pawnKey || recompute(pos) != pos.key ||
                    recompute_pawn(pos) != pos.pawnKey) {
                    printf("UNDO MISMATCH game=%d ply=%d move=%d key=%d side=%d ep=%d castle=%d hm=%d pawnKey=%d fen=%s\n",
                           game, ply, (int)m, (int)(pos.key != copy.key), (int)(pos.side != copy.side),
                           (int)(pos.ep != copy.ep), (int)(pos.castling != copy.castling),
                           (int)(pos.halfmove != copy.halfmove), (int)(pos.pawnKey != copy.pawnKey),
                           fen_of(pos).c_str());
                    if (++mismatches > 10) return 1;
                }
            }
            totalPromos += promos;
        }
        printf("  promotions exercised: %d\n", totalPromos);
    }
    printf("done, mismatches=%d\n", mismatches);
    return 0;
}
