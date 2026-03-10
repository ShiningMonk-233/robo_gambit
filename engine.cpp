#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <unordered_map>
#include <algorithm>

// RoboGambit 6x6 Constants
constexpr int BOARD_SIZE = 6;
constexpr uint64_t UNIVERSE = 0x0000000FFFFFFFFFULL; // 36 bits

enum Piece {
    EMPTY = 0,
    W_PAWN = 1, W_KNIGHT = 2, W_BISHOP = 3, W_QUEEN = 4, W_KING = 5,
    B_PAWN = 6, B_KNIGHT = 7, B_BISHOP = 8, B_QUEEN = 9, B_KING = 10
};

// The Bitboard State
struct BoardState {
    uint64_t bitboards[11] = {0}; // Index matches Piece enum
    uint64_t white_occupancy = 0;
    uint64_t black_occupancy = 0;
    uint64_t all_occupancy = 0;
    
    // Graveyard Tracking for promotions
    int graveyard[11] = {0}; 
};

// Transposition Table Entry
struct TTEntry {
    uint64_t hash;
    int depth;
    int score;
    int flag;
    uint32_t best_move;
};

// Global TT (Allocate ~256MB for the Jetson)
const int TT_SIZE = 8000000;
TTEntry* TT = new TTEntry[TT_SIZE];

// --- AI WILL FILL IN THE SEARCH AND MOVE GEN HERE ---

// ---------------------------------------------------------------------------
// C-Interface for Python ctypes
// ---------------------------------------------------------------------------
extern "C" {
    // We pass a pre-allocated char array to avoid memory leak issues across the C++/Python boundary
    void search_best_move(int* flat_board, bool playing_white, int current_ply, char* output_move) {
        BoardState state;
        
        // 1. Convert the flat 36-int array into the 11 Bitboards
        // 2. Run the iterative deepening Alpha-Beta search
        // 3. Format the best move as a string (e.g., "1:A5->A6=4")
        // 4. Copy the string into output_move
    }
}