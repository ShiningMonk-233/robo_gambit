#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <cstdlib>

#ifdef __linux__
#include <sched.h>
#include <pthread.h>
#endif

// ===========================================================================
// *** CHANGE THIS ONE NUMBER TO MATCH YOUR CPU ***
//
//   How many logical threads does your CPU have?
//
//   Intel i7-13700HX (laptop)   -->  24   (8 P-cores x2 HT + 8 E-cores)
//   Intel i9-13900HX (laptop)   -->  32
//   Intel i7-12700K  (desktop)  -->  20
//   Intel i9-12900K  (desktop)  -->  24
//   AMD Ryzen 9 7900X           -->  24
//   AMD Ryzen 7 7700X           -->  16
//   AMD Ryzen 5 7600X           -->  12
//   Apple M1         (8-core)   -->  8
//   Apple M2 Pro     (12-core)  -->  12
//   Apple M3 Max     (16-core)  -->  16
//
//   Not sure? Run this in your terminal:
//     Linux/Mac:  nproc
//     Windows:    echo %NUMBER_OF_PROCESSORS%
//
//   Set to 0 to let the OS decide automatically.
// ===========================================================================
constexpr int USER_THREAD_COUNT = 0; // <--- CHANGE THIS NUMBER, e.g. 24

static int get_num_threads()
{
    if (USER_THREAD_COUNT > 0) return USER_THREAD_COUNT;
    int hw = (int)std::thread::hardware_concurrency();
    return (hw >= 1) ? hw : 1;
}
const int NUM_THREADS = get_num_threads();

inline void pin_thread_to_core(int core_id)
{
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id % NUM_THREADS, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
constexpr int BOARD_SIZE = 6;
constexpr uint64_t UNIVERSE = 0x0000000FFFFFFFFFULL;

enum Piece
{
    EMPTY = 0,
    W_PAWN = 1, W_KNIGHT = 2, W_BISHOP = 3, W_QUEEN = 4, W_KING = 5,
    B_PAWN = 6, B_KNIGHT = 7, B_BISHOP = 8, B_QUEEN = 9, B_KING = 10
};

inline bool is_white(int p) { return p >= W_PAWN && p <= W_KING; }
inline bool is_black(int p) { return p >= B_PAWN && p <= B_KING; }
inline bool same_side(int p1, int p2)
{
    if (p1 == EMPTY || p2 == EMPTY) return false;
    return (is_white(p1) && is_white(p2)) || (is_black(p1) && is_black(p2));
}
inline int sq_index(int r, int c) { return r * BOARD_SIZE + c; }
inline int sq_row(int idx)        { return idx / BOARD_SIZE; }
inline int sq_col(int idx)        { return idx % BOARD_SIZE; }
inline bool in_bounds(int r, int c) { return (unsigned)r < 6u && (unsigned)c < 6u; }

constexpr int PIECE_VALUES[11] = {
    0, 100, 300, 320, 900, 20000, -100, -300, -320, -900, -20000 };

constexpr int INITIAL_COUNTS[11] = {
    0, 6, 2, 2, 1, 1, 6, 2, 2, 1, 1 };

const int ORTHO_DIRS[4][2]  = {{-1,0},{1,0},{0,-1},{0,1}};
const int DIAG_DIRS[4][2]   = {{-1,-1},{-1,1},{1,-1},{1,1}};
const int KNIGHT_DIRS[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};

// ---------------------------------------------------------------------------
// Zobrist
// ---------------------------------------------------------------------------
uint64_t ZOBRIST_TABLE[11][36];
uint64_t ZOBRIST_BLACK_TO_MOVE;
uint64_t ZOBRIST_GRAVEYARD[11][4];

std::mt19937_64 rng_zob(42);
void init_zobrist()
{
    static bool done = false;
    if (done) return;
    done = true;
    for (int p = 0; p <= 10; ++p)
        for (int s = 0; s < 36; ++s)
            ZOBRIST_TABLE[p][s] = rng_zob();
    ZOBRIST_BLACK_TO_MOVE = rng_zob();
    for (int p : {W_QUEEN,W_BISHOP,W_KNIGHT,B_QUEEN,B_BISHOP,B_KNIGHT})
        for (int c = 1; c <= INITIAL_COUNTS[p]; ++c)
            ZOBRIST_GRAVEYARD[p][c] = rng_zob();
}

// ---------------------------------------------------------------------------
// Board State — incremental eval score stored inside
// ---------------------------------------------------------------------------
struct BoardState
{
    uint64_t bitboards[11] = {0};
    uint64_t white_occupancy = 0;
    uint64_t black_occupancy = 0;
    uint64_t all_occupancy   = 0;
    int      squares[36]     = {0};
    int      graveyard[11]   = {0};
    bool     white_to_move   = true;
    uint64_t hash            = 0;
    int      eval_score      = 0; // incremental material+PST score
};

// ---------------------------------------------------------------------------
// PSTs (compile-time flat arrays for O(1) lookup)
// ---------------------------------------------------------------------------
// Indexed as PST_FLAT[piece][sq] — built at startup
int PST_FLAT[11][36];

int PST_KNIGHT_2D[6][6] = {
    {-20,-10,-10,-10,-10,-20},
    {-10,  5, 10, 10,  5,-10},
    {-10, 10, 20, 20, 10,-10},
    {-10, 10, 20, 20, 10,-10},
    {-10,  5, 10, 10,  5,-10},
    {-20,-10,-10,-10,-10,-20}};
int PST_BISHOP_2D[6][6] = {
    {-10,-5,-5,-5,-5,-10},
    { -5, 5,10,10, 5, -5},
    { -5,10,15,15,10, -5},
    { -5,10,15,15,10, -5},
    { -5, 5,10,10, 5, -5},
    {-10,-5,-5,-5,-5,-10}};
int PST_PAWN_W_2D[6][6] = {
    { 0, 0, 0, 0, 0, 0},
    { 0, 0, 0, 0, 0, 0},
    {10,10,15,15,10,10},
    {20,20,25,25,20,20},
    {30,30,40,40,30,30},
    { 0, 0, 0, 0, 0, 0}};
int PST_QUEEN_2D[6][6] = {
    {-10,-5,-5,-5,-5,-10},
    { -5, 0, 0, 0, 0, -5},
    { -5, 0, 5, 5, 0, -5},
    { -5, 0, 5, 5, 0, -5},
    { -5, 0, 0, 0, 0, -5},
    {-10,-5,-5,-5,-5,-10}};
int PST_KING_W_2D[6][6] = {
    { 20, 20, 10, 10, 20, 20},
    {  0,  0,  0,  0,  0,  0},
    {-10,-20,-20,-20,-20,-10},
    {-20,-30,-40,-40,-30,-20},
    {-30,-40,-50,-50,-40,-30},
    {-40,-50,-60,-60,-50,-40}};

void init_psts()
{
    static bool done = false;
    if (done) return;
    done = true;
    for (int sq = 0; sq < 36; ++sq)
    {
        int r = sq_row(sq), c = sq_col(sq);
        PST_FLAT[W_PAWN][sq]   =  PST_PAWN_W_2D[r][c];
        PST_FLAT[B_PAWN][sq]   = -PST_PAWN_W_2D[5-r][c];
        PST_FLAT[W_KNIGHT][sq] =  PST_KNIGHT_2D[r][c];
        PST_FLAT[B_KNIGHT][sq] = -PST_KNIGHT_2D[r][c];
        PST_FLAT[W_BISHOP][sq] =  PST_BISHOP_2D[r][c];
        PST_FLAT[B_BISHOP][sq] = -PST_BISHOP_2D[r][c];
        PST_FLAT[W_QUEEN][sq]  =  PST_QUEEN_2D[r][c];
        PST_FLAT[B_QUEEN][sq]  = -PST_QUEEN_2D[r][c];
        PST_FLAT[W_KING][sq]   =  PST_KING_W_2D[r][c];
        PST_FLAT[B_KING][sq]   = -PST_KING_W_2D[5-r][c];
        PST_FLAT[EMPTY][sq]    = 0;
    }
}

// Incremental eval delta: adding piece p at sq
inline int piece_eval_delta(int p, int sq)
{
    return PIECE_VALUES[p] + PST_FLAT[p][sq];
}

// ---------------------------------------------------------------------------
// Transposition Table — lock-free atomics
// ---------------------------------------------------------------------------
struct alignas(16) TTEntry
{
    std::atomic<uint64_t> hash{0};
    std::atomic<uint64_t> data{0};
};

inline uint64_t pack_tt(int depth, int flag, int score, uint32_t move)
{
    uint32_t sc = (uint32_t)(score + 1000000);
    return ((uint64_t)(depth & 0xFF) << 56) |
           ((uint64_t)(flag  & 0x3 ) << 54) |
           ((uint64_t)(sc    & 0xFFFFF) << 34) |
           ((uint64_t)(move  & 0xFFFFFFFF));
}
inline void unpack_tt(uint64_t data, int &depth, int &flag, int &score, uint32_t &move)
{
    depth = (int)((data >> 56) & 0xFF);
    flag  = (int)((data >> 54) & 0x3);
    score = (int)((data >> 34) & 0xFFFFF) - 1000000;
    move  = (uint32_t)(data & 0xFFFFFFFF);
}

// TT sized to fit inside L3 cache as much as possible.
// i7-13700HX has 30MB L3. Each TTEntry = 16 bytes → 30MB/16 = ~1.9M entries.
// Use 2M entries = 32MB (slightly over but still very fast due to L3 prefetch).
const int TT_SIZE = 1 << 21; // 2097152, must be power of 2 for fast modulo
const int TT_MASK = TT_SIZE - 1;
TTEntry *TT = new TTEntry[TT_SIZE];

enum TTFlag { TT_EXACT=0, TT_LOWER=1, TT_UPPER=2 };
constexpr int MATE_VALUE = 99999;

// Prefetch next TT entry while we process the current node
inline void tt_prefetch(uint64_t h)
{
    __builtin_prefetch(&TT[h & TT_MASK], 0, 1);
}

inline int store_mate(int s, int ply)   { return s > 90000 ? s+ply : s < -90000 ? s-ply : s; }
inline int retrieve_mate(int s, int ply){ return s > 90000 ? s-ply : s < -90000 ? s+ply : s; }

bool tt_probe(uint64_t h, int depth, int ply, int &score, int &flag, uint32_t &best_move)
{
    TTEntry &e = TT[h & TT_MASK];
    if (e.hash.load(std::memory_order_relaxed) != h) return false;
    uint64_t data = e.data.load(std::memory_order_relaxed);
    int d, f, s; uint32_t mv;
    unpack_tt(data, d, f, s, mv);
    best_move = mv;
    if (d < depth) return false;
    score = retrieve_mate(s, ply);
    flag  = f;
    return true;
}

void tt_store(uint64_t h, int depth, int flag, int score, int ply, uint32_t best_move)
{
    TTEntry &e = TT[h & TT_MASK];
    uint64_t eh = e.hash.load(std::memory_order_relaxed);
    if (eh == h)
    {
        uint64_t ed = e.data.load(std::memory_order_relaxed);
        int old_d, old_f, old_s; uint32_t old_mv;
        unpack_tt(ed, old_d, old_f, old_s, old_mv);
        if (depth < old_d && flag != TT_EXACT) return; // don't replace deeper entries
    }
    e.hash.store(h, std::memory_order_relaxed);
    e.data.store(pack_tt(depth, flag, store_mate(score, ply), best_move),
                 std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Per-thread data (cache-line aligned to avoid false sharing)
// ---------------------------------------------------------------------------
struct alignas(64) ThreadData
{
    uint32_t killer_moves[64][2] = {};
    int      history_table[11][36] = {};  // [piece][sq] flat for cache friendliness
    uint64_t nodes         = 0;
    uint64_t cutoffs       = 0;
    uint64_t nmp_cutoffs   = 0;
    uint64_t lmr_reductions= 0;
    uint64_t lmr_researches= 0;
    uint64_t futility_prunes=0;
    int      thread_id     = 0;
};
ThreadData *THREAD_DATA = nullptr;

// Global search control
std::atomic<bool>     STOP_SEARCH{false};
std::atomic<int>      GLOBAL_BEST_SCORE{-1000000000};
std::atomic<uint32_t> GLOBAL_BEST_MOVE{0};
std::mutex            GLOBAL_BEST_MUTEX;

std::unordered_map<uint64_t,int> GAME_HISTORY;
std::mutex GAME_HISTORY_MUTEX;

// Search tuning
constexpr int LMR_MIN_MOVE_INDEX = 4;
constexpr int LMR_MIN_DEPTH      = 3;
constexpr int NMP_MIN_DEPTH      = 4;
constexpr int NMP_BASE_R         = 2;
constexpr bool NMP_ADAPTIVE      = true;
constexpr int NMP_MARGIN         = 60;
constexpr int NMP_MINOR_THRESHOLD= 320;

// Aspiration window initial delta
constexpr int ASP_WINDOW = 50;

// Futility pruning margins per depth
constexpr int FUTILITY_MARGIN[5] = { 0, 100, 200, 350, 550 };

// ---------------------------------------------------------------------------
// Move encoding
// ---------------------------------------------------------------------------
inline uint32_t encode_move(int from, int to, int piece, int promo)
{ return (from&63)|((to&63)<<6)|((piece&15)<<12)|((promo&15)<<16); }
inline int move_from(uint32_t m)  { return m & 63; }
inline int move_to(uint32_t m)    { return (m>>6)&63; }
inline int move_piece(uint32_t m) { return (m>>12)&15; }
inline int move_promo(uint32_t m) { return (m>>16)&15; }

// ---------------------------------------------------------------------------
// Hash helpers
// ---------------------------------------------------------------------------
inline void hash_piece(BoardState &st, int sq, int piece) { st.hash ^= ZOBRIST_TABLE[piece][sq]; }
inline void hash_side(BoardState &st)  { st.hash ^= ZOBRIST_BLACK_TO_MOVE; }
inline void hash_grave(BoardState &st, int piece, int before, int after)
{
    if (before > 0) st.hash ^= ZOBRIST_GRAVEYARD[piece][before];
    if (after  > 0) st.hash ^= ZOBRIST_GRAVEYARD[piece][after];
}

// ---------------------------------------------------------------------------
// Board init
// ---------------------------------------------------------------------------
void init_board_from_array(BoardState &st, int *flat_board, bool playing_white)
{
    init_zobrist();
    init_psts();
    st.white_occupancy = st.black_occupancy = st.all_occupancy = 0;
    std::memset(st.bitboards, 0, sizeof(st.bitboards));
    std::memset(st.squares,   0, sizeof(st.squares));
    std::memset(st.graveyard, 0, sizeof(st.graveyard));
    st.hash = 0;
    st.eval_score = 0;

    int counts[11] = {0};
    for (int sq = 0; sq < 36; ++sq)
    {
        int p = flat_board[sq];
        st.squares[sq] = p;
        if (p != EMPTY)
        {
            st.bitboards[p] |= (uint64_t(1) << sq);
            if (is_white(p)) st.white_occupancy |= (uint64_t(1) << sq);
            else             st.black_occupancy |= (uint64_t(1) << sq);
            counts[p]++;
            hash_piece(st, sq, p);
            st.eval_score += piece_eval_delta(p, sq);
        }
    }
    st.all_occupancy = st.white_occupancy | st.black_occupancy;
    st.white_to_move = playing_white;
    if (!playing_white) hash_side(st);

    for (int p = 0; p <= 10; ++p)
    {
        if (INITIAL_COUNTS[p] > 0)
        {
            int miss = INITIAL_COUNTS[p] - counts[p];
            if (miss > 0)
            {
                st.graveyard[p] = miss;
                if (p==W_QUEEN||p==W_BISHOP||p==W_KNIGHT||
                    p==B_QUEEN||p==B_BISHOP||p==B_KNIGHT)
                    hash_grave(st, p, 0, miss);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Attack detection
// ---------------------------------------------------------------------------
bool is_attacked(const BoardState &st, int kr, int kc, bool by_white)
{
    auto at = [&](int r, int c) -> int
    {
        if (!in_bounds(r,c)) return EMPTY;
        return st.squares[sq_index(r,c)];
    };
    for (auto &d : ORTHO_DIRS)
    {
        int r=kr+d[0], c=kc+d[1];
        while (in_bounds(r,c)) {
            int p=at(r,c);
            if (p!=EMPTY) { if ((by_white&&p==W_QUEEN)||(!by_white&&p==B_QUEEN)) return true; break; }
            r+=d[0]; c+=d[1];
        }
    }
    for (auto &d : DIAG_DIRS)
    {
        int r=kr+d[0], c=kc+d[1];
        while (in_bounds(r,c)) {
            int p=at(r,c);
            if (p!=EMPTY) {
                if (by_white  && (p==W_BISHOP||p==W_QUEEN)) return true;
                if (!by_white && (p==B_BISHOP||p==B_QUEEN)) return true;
                break;
            }
            r+=d[0]; c+=d[1];
        }
    }
    for (auto &d : KNIGHT_DIRS)
    {
        int r=kr+d[0], c=kc+d[1];
        if (!in_bounds(r,c)) continue;
        int p=at(r,c);
        if (by_white&&p==W_KNIGHT) return true;
        if (!by_white&&p==B_KNIGHT) return true;
    }
    int pdr = by_white ? -1 : 1;
    for (int dc : {-1,1}) {
        int p=at(kr+pdr, kc+dc);
        if (by_white&&p==W_PAWN) return true;
        if (!by_white&&p==B_PAWN) return true;
    }
    for (int dr=-1;dr<=1;++dr) for (int dc=-1;dc<=1;++dc) {
        if (!dr&&!dc) continue;
        int p=at(kr+dr,kc+dc);
        if (by_white&&p==W_KING) return true;
        if (!by_white&&p==B_KING) return true;
    }
    return false;
}

bool is_in_check(const BoardState &st, bool white_king)
{
    int kp = white_king ? W_KING : B_KING;
    for (int sq=0;sq<36;++sq)
        if (st.squares[sq]==kp)
            return is_attacked(st, sq_row(sq), sq_col(sq), !white_king);
    return false;
}

// ---------------------------------------------------------------------------
// Move generation
// ---------------------------------------------------------------------------
void get_pawn_moves(const BoardState &st, int r, int c, int piece, std::vector<uint32_t> &out)
{
    bool is_w = is_white(piece);
    int dir = is_w ? 1 : -1;
    int promo_rank = is_w ? 5 : 0;
    int from_sq = sq_index(r,c);
    auto at = [&](int rr, int cc) -> int {
        if (!in_bounds(rr,cc)) return EMPTY;
        return st.squares[sq_index(rr,cc)];
    };
    auto add = [&](int nr, int nc) {
        int dsq = sq_index(nr,nc);
        if (nr==promo_rank) {
            if (is_w) {
                if (st.graveyard[W_QUEEN])  out.push_back(encode_move(from_sq,dsq,piece,W_QUEEN));
                if (st.graveyard[W_BISHOP]) out.push_back(encode_move(from_sq,dsq,piece,W_BISHOP));
                if (st.graveyard[W_KNIGHT]) out.push_back(encode_move(from_sq,dsq,piece,W_KNIGHT));
            } else {
                if (st.graveyard[B_QUEEN])  out.push_back(encode_move(from_sq,dsq,piece,B_QUEEN));
                if (st.graveyard[B_BISHOP]) out.push_back(encode_move(from_sq,dsq,piece,B_BISHOP));
                if (st.graveyard[B_KNIGHT]) out.push_back(encode_move(from_sq,dsq,piece,B_KNIGHT));
            }
        } else { out.push_back(encode_move(from_sq,dsq,piece,0)); }
    };
    int nr=r+dir;
    if (in_bounds(nr,c)&&at(nr,c)==EMPTY) add(nr,c);
    for (int dc:{-1,1}) {
        if (!in_bounds(nr,c+dc)) continue;
        int t=at(nr,c+dc);
        if (t!=EMPTY&&!same_side(piece,t)) add(nr,c+dc);
    }
}

void get_knight_moves(const BoardState &st, int r, int c, int piece, std::vector<uint32_t> &out)
{
    int from_sq=sq_index(r,c);
    for (auto &d:KNIGHT_DIRS) {
        int nr=r+d[0],nc=c+d[1];
        if (!in_bounds(nr,nc)) continue;
        int t=st.squares[sq_index(nr,nc)];
        if (t==EMPTY||!same_side(piece,t))
            out.push_back(encode_move(from_sq,sq_index(nr,nc),piece,0));
    }
}

void get_sliding_moves(const BoardState &st, int r, int c, int piece,
                       const int dirs[][2], int n, std::vector<uint32_t> &out)
{
    int from_sq=sq_index(r,c);
    for (int i=0;i<n;++i) {
        int dr=dirs[i][0],dc=dirs[i][1],nr=r+dr,nc=c+dc;
        while (in_bounds(nr,nc)) {
            int t=st.squares[sq_index(nr,nc)];
            if (t==EMPTY) out.push_back(encode_move(from_sq,sq_index(nr,nc),piece,0));
            else { if (!same_side(piece,t)) out.push_back(encode_move(from_sq,sq_index(nr,nc),piece,0)); break; }
            nr+=dr; nc+=dc;
        }
    }
}

void get_king_moves(const BoardState &st, int r, int c, int piece, std::vector<uint32_t> &out)
{
    int from_sq=sq_index(r,c);
    for (int dr=-1;dr<=1;++dr) for (int dc=-1;dc<=1;++dc) {
        if (!dr&&!dc) continue;
        int nr=r+dr,nc=c+dc;
        if (!in_bounds(nr,nc)) continue;
        int t=st.squares[sq_index(nr,nc)];
        if (t==EMPTY||!same_side(piece,t))
            out.push_back(encode_move(from_sq,sq_index(nr,nc),piece,0));
    }
}

void generate_pseudo_moves(const BoardState &st, bool playing_white, std::vector<uint32_t> &out)
{
    out.clear();
    for (int sq=0;sq<36;++sq) {
        int p=st.squares[sq];
        if (!p||is_white(p)!=playing_white) continue;
        int r=sq_row(sq),c=sq_col(sq);
        switch(p) {
            case W_PAWN: case B_PAWN:   get_pawn_moves(st,r,c,p,out); break;
            case W_KNIGHT: case B_KNIGHT: get_knight_moves(st,r,c,p,out); break;
            case W_BISHOP: case B_BISHOP: get_sliding_moves(st,r,c,p,DIAG_DIRS,4,out); break;
            case W_QUEEN:  case B_QUEEN:
                get_sliding_moves(st,r,c,p,DIAG_DIRS,4,out);
                get_sliding_moves(st,r,c,p,ORTHO_DIRS,4,out); break;
            case W_KING: case B_KING: get_king_moves(st,r,c,p,out); break;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast make/unmake — only touches changed squares, no full rebuild
// ---------------------------------------------------------------------------
struct UndoInfo
{
    int      captured_piece;
    int      from_sq, to_sq, piece, promo;
    int      grave_before[11];
    uint64_t hash_before;
    int      eval_before;
    bool     white_to_move_before;
};

void make_move(BoardState &st, uint32_t m, UndoInfo &ui)
{
    ui.from_sq   = move_from(m);
    ui.to_sq     = move_to(m);
    ui.piece     = move_piece(m);
    ui.promo     = move_promo(m);
    ui.captured_piece     = st.squares[ui.to_sq];
    ui.hash_before        = st.hash;
    ui.eval_before        = st.eval_score;
    ui.white_to_move_before = st.white_to_move;
    std::memcpy(ui.grave_before, st.graveyard, sizeof(st.graveyard));

    const int from=ui.from_sq, to=ui.to_sq, piece=ui.piece;
    const int promo=ui.promo, captured=ui.captured_piece;
    const uint64_t from_bb = uint64_t(1)<<from;
    const uint64_t to_bb   = uint64_t(1)<<to;
    const int placed = promo ? promo : piece;

    // Hash
    hash_side(st);
    st.white_to_move = !st.white_to_move;
    hash_piece(st, from, piece);
    if (captured) hash_piece(st, to, captured);
    hash_piece(st, to, placed);

    // Squares
    st.squares[from] = EMPTY;
    st.squares[to]   = placed;

    // Incremental eval
    st.eval_score -= piece_eval_delta(piece, from);
    if (captured) st.eval_score -= piece_eval_delta(captured, to);
    st.eval_score += piece_eval_delta(placed, to);

    // Bitboards — surgical update
    st.bitboards[piece]  &= ~from_bb;
    st.bitboards[placed] |=  to_bb;
    if (captured) st.bitboards[captured] &= ~to_bb;

    if (is_white(piece)) {
        st.white_occupancy = (st.white_occupancy & ~from_bb) | to_bb;
    } else {
        st.black_occupancy = (st.black_occupancy & ~from_bb) | to_bb;
    }
    if (captured) {
        if (is_white(captured)) st.white_occupancy &= ~to_bb;
        else                    st.black_occupancy &= ~to_bb;
    }
    st.all_occupancy = st.white_occupancy | st.black_occupancy;

    // Graveyard
    if (captured &&
        (captured==W_QUEEN||captured==W_BISHOP||captured==W_KNIGHT||
         captured==B_QUEEN||captured==B_BISHOP||captured==B_KNIGHT))
    {
        int b=st.graveyard[captured]; st.graveyard[captured]=b+1;
        hash_grave(st,captured,b,b+1);
    }
    if (promo &&
        (promo==W_QUEEN||promo==W_BISHOP||promo==W_KNIGHT||
         promo==B_QUEEN||promo==B_BISHOP||promo==B_KNIGHT))
    {
        int b=st.graveyard[promo]; int a=std::max(0,b-1);
        st.graveyard[promo]=a;
        hash_grave(st,promo,b,a);
    }
}

void unmake_move(BoardState &st, const UndoInfo &ui)
{
    // Restore saved state — no loops, no memset on bitboards
    st.hash            = ui.hash_before;
    st.eval_score      = ui.eval_before;
    st.white_to_move   = ui.white_to_move_before;
    std::memcpy(st.graveyard, ui.grave_before, sizeof(st.graveyard));

    const int from=ui.from_sq, to=ui.to_sq, piece=ui.piece;
    const int promo=ui.promo, captured=ui.captured_piece;
    const uint64_t from_bb=uint64_t(1)<<from, to_bb=uint64_t(1)<<to;
    const int placed = promo ? promo : piece;

    // Squares
    st.squares[from] = piece;
    st.squares[to]   = captured;

    // Bitboards — surgical undo
    st.bitboards[piece]  |=  from_bb;
    st.bitboards[placed] &= ~to_bb;
    if (captured) st.bitboards[captured] |= to_bb;

    if (is_white(piece)) {
        st.white_occupancy = (st.white_occupancy & ~to_bb) | from_bb;
    } else {
        st.black_occupancy = (st.black_occupancy & ~to_bb) | from_bb;
    }
    if (captured) {
        if (is_white(captured)) st.white_occupancy |= to_bb;
        else                    st.black_occupancy |= to_bb;
    }
    st.all_occupancy = st.white_occupancy | st.black_occupancy;
}

// ---------------------------------------------------------------------------
// Legal move generation (make/check/unmake filter)
// ---------------------------------------------------------------------------
void generate_legal_moves(BoardState &st, bool playing_white, std::vector<uint32_t> &out)
{
    std::vector<uint32_t> pseudo;
    generate_pseudo_moves(st, playing_white, pseudo);
    out.clear();
    out.reserve(pseudo.size());

    int our_king = playing_white ? W_KING : B_KING;
    int king_sq  = -1;
    for (int sq=0;sq<36;++sq) if (st.squares[sq]==our_king) { king_sq=sq; break; }
    if (king_sq<0) return;
    int king_r=sq_row(king_sq), king_c=sq_col(king_sq);

    for (uint32_t m : pseudo)
    {
        int from=move_from(m), to=move_to(m), piece=move_piece(m), promo=move_promo(m);
        UndoInfo ui;
        make_move(st, m, ui);
        int kr = (piece==our_king) ? sq_row(to) : king_r;
        int kc = (piece==our_king) ? sq_col(to) : king_c;
        if (!is_attacked(st, kr, kc, !playing_white)) out.push_back(m);
        unmake_move(st, ui);
    }
}

// ---------------------------------------------------------------------------
// Evaluation — now just returns the incremental score + passed pawn bonus
// (incremental handles material+PST; we only add passed pawn here)
// ---------------------------------------------------------------------------
int evaluate(const BoardState &st)
{
    int score = st.eval_score;
    int wq_missing = st.graveyard[W_QUEEN] > 0 ? 1 : 0;
    int bq_missing = st.graveyard[B_QUEEN] > 0 ? 1 : 0;

    // Passed pawn bonus (can't be incremental easily, but loop is small on 6x6)
    for (int sq=0;sq<36;++sq)
    {
        int p=st.squares[sq];
        if (p==W_PAWN) {
            int r=sq_row(sq),c=sq_col(sq);
            bool passed=true;
            for (int rr=r+1;rr<6;++rr) if (st.squares[sq_index(rr,c)]==B_PAWN){passed=false;break;}
            if (passed) {
                if (r<5&&st.squares[sq_index(r+1,c)]!=EMPTY&&is_black(st.squares[sq_index(r+1,c)])) score-=40;
                if (r==4&&wq_missing) score+=120;
            }
        } else if (p==B_PAWN) {
            int r=sq_row(sq),c=sq_col(sq);
            bool passed=true;
            for (int rr=r-1;rr>=0;--rr) if (st.squares[sq_index(rr,c)]==W_PAWN){passed=false;break;}
            if (passed) {
                if (r>0&&st.squares[sq_index(r-1,c)]!=EMPTY&&is_white(st.squares[sq_index(r-1,c)])) score+=40;
                if (r==1&&bq_missing) score-=120;
            }
        }
    }
    return score;
}

// ---------------------------------------------------------------------------
// SEE, NMP, move ordering
// ---------------------------------------------------------------------------
int nmp_reduction(int depth) { return (NMP_ADAPTIVE&&depth>4) ? 3 : 2; }

bool nmp_is_safe(const BoardState &st, bool playing_white, int alpha, int beta)
{
    if (is_in_check(st, playing_white)) return false;
    int wm=0,bm=0;
    for (int sq=0;sq<36;++sq) {
        int p=st.squares[sq];
        if (p==W_KNIGHT||p==W_BISHOP||p==W_QUEEN) wm+=std::abs(PIECE_VALUES[p]);
        else if (p==B_KNIGHT||p==B_BISHOP||p==B_QUEEN) bm+=std::abs(PIECE_VALUES[p]);
    }
    if (wm<NMP_MINOR_THRESHOLD&&bm<NMP_MINOR_THRESHOLD) return false;
    int stat=evaluate(st);
    return playing_white ? stat>=beta+NMP_MARGIN : stat<=alpha-NMP_MARGIN;
}

int static_exchange_evaluation(const BoardState &st, int sr, int sc, int dr, int dc)
{
    int piece_captured=st.squares[sq_index(dr,dc)];
    if (!piece_captured) return 0;
    int piece_moved=st.squares[sq_index(sr,sc)];
    bool is_w=is_white(piece_moved);
    int enemies=0,allies=-1;
    auto tally=[&](int p){ if(is_white(p)==is_w) allies++; else enemies++; };
    auto at=[&](int r,int c)->int{ return in_bounds(r,c)?st.squares[sq_index(r,c)]:0; };
    for (auto &d:ORTHO_DIRS){int r=dr+d[0],c=dc+d[1];while(in_bounds(r,c)){int p=at(r,c);if(p){if(p==W_QUEEN||p==B_QUEEN)tally(p);break;}r+=d[0];c+=d[1];}}
    for (auto &d:DIAG_DIRS){int r=dr+d[0],c=dc+d[1];while(in_bounds(r,c)){int p=at(r,c);if(p){if(p==W_BISHOP||p==B_BISHOP||p==W_QUEEN||p==B_QUEEN)tally(p);break;}r+=d[0];c+=d[1];}}
    for (auto &d:KNIGHT_DIRS){int p=at(dr+d[0],dc+d[1]);if(p==W_KNIGHT||p==B_KNIGHT)tally(p);}
    for (int cd:{-1,1}){
        int p=at(dr-1,dc+cd); if(p==W_PAWN)tally(p);
        p=at(dr+1,dc+cd); if(p==B_PAWN)tally(p);
    }
    for(int dr2=-1;dr2<=1;++dr2)for(int dc2=-1;dc2<=1;++dc2){
        if(!dr2&&!dc2)continue; int p=at(dr+dr2,dc+dc2);
        if(p==W_KING||p==B_KING)tally(p);
    }
    return (enemies>allies) ? -std::abs(PIECE_VALUES[piece_captured])
                            :  std::abs(PIECE_VALUES[piece_captured]);
}

int score_move(uint32_t m, const BoardState &st, int ply, uint32_t tt_move, ThreadData &td)
{
    if (tt_move && m==tt_move) return 2'000'000;
    int from=move_from(m),to=move_to(m),piece=move_piece(m),promo=move_promo(m);
    int target=st.squares[to];
    if (target) {
        int see=static_exchange_evaluation(st,sq_row(from),sq_col(from),sq_row(to),sq_col(to));
        if (see<0) return 1000+see;
        return 1'000'000+(10*std::abs(PIECE_VALUES[target])-std::abs(PIECE_VALUES[piece]))+see;
    }
    if (promo) return 950'000;
    int pl=std::min(ply,63);
    if (m==td.killer_moves[pl][0]) return 900'000;
    if (m==td.killer_moves[pl][1]) return 800'000;
    return std::min(td.history_table[piece][to], 700'000);
}

// ---------------------------------------------------------------------------
// Quiescence
// ---------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;

int quiescence(BoardState &st, int alpha, int beta, bool maximizing,
               const Clock::time_point &start_t, double time_limit, ThreadData &td)
{
    if ((td.nodes & 1023)==0) {
        if (STOP_SEARCH.load(std::memory_order_relaxed)) throw std::runtime_error("stop");
        if (std::chrono::duration<double>(Clock::now()-start_t).count()>time_limit) {
            STOP_SEARCH.store(true,std::memory_order_relaxed); throw std::runtime_error("stop");
        }
    }
    td.nodes++;

    int stand_pat=evaluate(st);
    if (maximizing) { if (stand_pat>=beta) return beta; if (stand_pat>alpha) alpha=stand_pat; }
    else            { if (stand_pat<=alpha) return alpha; if (stand_pat<beta) beta=stand_pat; }

    std::vector<uint32_t> all_moves, safe;
    generate_legal_moves(st, maximizing, all_moves);
    safe.reserve(8);
    for (uint32_t m:all_moves) {
        int to=move_to(m),promo=move_promo(m);
        if (!st.squares[to]&&!promo) continue;
        if (promo) { safe.push_back(m); continue; }
        int from=move_from(m);
        if (static_exchange_evaluation(st,sq_row(from),sq_col(from),sq_row(to),sq_col(to))>=0)
            safe.push_back(m);
    }
    std::sort(safe.begin(),safe.end(),[&](uint32_t a,uint32_t b){
        return score_move(a,st,0,0,td)>score_move(b,st,0,0,td);
    });
    for (uint32_t m:safe) {
        UndoInfo ui; make_move(st,m,ui);
        // Prefetch TT for child
        tt_prefetch(st.hash);
        int val=quiescence(st,alpha,beta,!maximizing,start_t,time_limit,td);
        unmake_move(st,ui);
        if (maximizing) { if (val>alpha) alpha=val; if (alpha>=beta) return beta; }
        else            { if (val<beta)  beta=val;  if (beta<=alpha) return alpha; }
    }
    return maximizing ? alpha : beta;
}

// ---------------------------------------------------------------------------
// Minimax with alpha-beta + all optimizations
// ---------------------------------------------------------------------------
int minimax(BoardState &st, int depth, int alpha, int beta, bool maximizing, int ply,
            const Clock::time_point &start_t, double time_limit, bool null_allowed,
            ThreadData &td, std::unordered_map<uint64_t,int> &local_rep)
{
    uint64_t h=st.hash;

    // Repetition
    if (local_rep.count(h)&&local_rep[h]>=2) return 0;
    { std::lock_guard<std::mutex> lk(GAME_HISTORY_MUTEX);
      if (GAME_HISTORY.count(h)&&GAME_HISTORY[h]>=2) return 0; }

    int orig_alpha=alpha;
    uint32_t tt_best=0; int tt_score=0,tt_flag=0;
    bool tt_hit=tt_probe(h,depth,ply,tt_score,tt_flag,tt_best);
    if (tt_hit) {
        if (tt_flag==TT_EXACT) return tt_score;
        if (tt_flag==TT_LOWER) alpha=std::max(alpha,tt_score);
        if (tt_flag==TT_UPPER) beta =std::min(beta, tt_score);
        if (alpha>=beta) return tt_score;
    }

    if (depth==0) return quiescence(st,alpha,beta,maximizing,start_t,time_limit,td);

    if ((td.nodes&1023)==0) {
        if (STOP_SEARCH.load(std::memory_order_relaxed)) throw std::runtime_error("stop");
        if (std::chrono::duration<double>(Clock::now()-start_t).count()>time_limit) {
            STOP_SEARCH.store(true,std::memory_order_relaxed); throw std::runtime_error("stop");
        }
    }
    td.nodes++;

    bool in_check=is_in_check(st,maximizing);

    // Futility pruning (don't prune if in check or near root)
    if (!in_check && depth<=4 && ply>0)
    {
        int static_eval=evaluate(st);
        int margin = FUTILITY_MARGIN[depth];
        if (maximizing && static_eval+margin<=alpha) { td.futility_prunes++; return alpha; }
        if (!maximizing&& static_eval-margin>=beta)  { td.futility_prunes++; return beta;  }
    }

    // Null move pruning
    if (null_allowed&&depth>=NMP_MIN_DEPTH&&!in_check&&nmp_is_safe(st,maximizing,alpha,beta))
    {
        int R=nmp_reduction(depth);
        BoardState backup=st;
        hash_side(st); st.white_to_move=!st.white_to_move;
        int ns=minimax(st,std::max(0,depth-R-1),alpha,beta,!maximizing,ply+1,
                       start_t,time_limit,false,td,local_rep);
        st=backup;
        if ((maximizing&&ns>=beta)||(!maximizing&&ns<=alpha)) {
            td.nmp_cutoffs++;
            int cv=maximizing?beta:alpha;
            tt_store(h,depth,maximizing?TT_LOWER:TT_UPPER,cv,ply,0);
            return cv;
        }
    }

    std::vector<uint32_t> moves;
    generate_legal_moves(st,maximizing,moves);
    if (moves.empty()) {
        for (int sq=0;sq<36;++sq) {
            int kp=maximizing?W_KING:B_KING;
            if (st.squares[sq]==kp)
                return is_attacked(st,sq_row(sq),sq_col(sq),!maximizing)
                       ? (maximizing?-(MATE_VALUE-ply):(MATE_VALUE-ply)) : 0;
        }
        return 0;
    }

    std::sort(moves.begin(),moves.end(),[&](uint32_t a,uint32_t b){
        return score_move(a,st,ply,tt_best,td)>score_move(b,st,ply,tt_best,td);
    });

    int best_v = maximizing ? -1000000000 : 1000000000;
    uint32_t best_move=moves[0];

    for (size_t i=0;i<moves.size();++i)
    {
        uint32_t m=moves[i];
        int from=move_from(m),to=move_to(m),piece=move_piece(m),promo=move_promo(m);
        int captured=st.squares[to];
        int dr=sq_row(to);
        int extension=((piece==W_PAWN&&dr==4)||(piece==B_PAWN&&dr==1))&&!promo?1:0;
        if (in_check) extension=std::max(extension,1); // check extension

        bool is_capture=(captured!=EMPTY);
        bool is_promo=(promo!=0);
        int pl=std::min(ply,63);
        bool is_killer=(m==td.killer_moves[pl][0]||m==td.killer_moves[pl][1]);
        bool use_lmr=(i>=(size_t)LMR_MIN_MOVE_INDEX&&depth>=LMR_MIN_DEPTH
                      &&!is_capture&&!is_promo&&!in_check&&!is_killer&&extension==0);

        UndoInfo ui;
        make_move(st,m,ui);
        uint64_t ch=st.hash;
        // Prefetch TT for child position
        tt_prefetch(ch);
        local_rep[ch]++;

        int val;
        if (use_lmr) {
            int R=std::min(std::max(1,(int)(std::log(depth)*std::log((int)i+1)/2.0)),depth-2);
            td.lmr_reductions++;
            int la=maximizing?alpha:beta-1, lb=maximizing?alpha+1:beta;
            val=minimax(st,depth-1-R+extension,la,lb,!maximizing,ply+1,start_t,time_limit,true,td,local_rep);
            if ((maximizing&&val>alpha)||(!maximizing&&val<beta)) {
                td.lmr_researches++;
                val=minimax(st,depth-1+extension,alpha,beta,!maximizing,ply+1,start_t,time_limit,true,td,local_rep);
            }
        } else {
            val=minimax(st,depth-1+extension,alpha,beta,!maximizing,ply+1,start_t,time_limit,true,td,local_rep);
        }

        local_rep[ch]--;
        unmake_move(st,ui);

        if (maximizing) { if (val>best_v){best_v=val;best_move=m;} if (val>alpha) alpha=val; }
        else            { if (val<best_v){best_v=val;best_move=m;} if (val<beta)  beta=val;  }

        if (beta<=alpha) {
            if (!is_capture) {
                if (m!=td.killer_moves[pl][0]) { td.killer_moves[pl][1]=td.killer_moves[pl][0]; td.killer_moves[pl][0]=m; }
                td.history_table[piece][to]+=depth*depth;
            }
            td.cutoffs++;
            break;
        }
    }

    int flag=(best_v<=orig_alpha)?TT_UPPER:(best_v>=beta)?TT_LOWER:TT_EXACT;
    tt_store(h,depth,flag,best_v,ply,best_move);
    return best_v;
}

// ---------------------------------------------------------------------------
// Format move string
// ---------------------------------------------------------------------------
std::string format_move_str(uint32_t m)
{
    int from=move_from(m),to=move_to(m),piece=move_piece(m),promo=move_promo(m);
    const char files[6]={'A','B','C','D','E','F'};
    auto cell=[&](int sq)->std::string{
        std::string s; s+=files[sq_col(sq)]; s+=char('1'+sq_row(sq)); return s;
    };
    std::string r=std::to_string(piece)+":"+cell(from)+"->"+cell(to);
    if (promo) r+="="+std::to_string(promo);
    return r;
}

void reset_thread_data()
{
    for (int t=0;t<NUM_THREADS;++t) {
        auto &td=THREAD_DATA[t];
        std::memset(td.killer_moves,0,sizeof(td.killer_moves));
        std::memset(td.history_table,0,sizeof(td.history_table));
        td.nodes=td.cutoffs=td.nmp_cutoffs=td.lmr_reductions=td.lmr_researches=td.futility_prunes=0;
        td.thread_id=t;
    }
}

// ---------------------------------------------------------------------------
// Root search with aspiration windows + Lazy SMP
// ---------------------------------------------------------------------------
extern "C"
{
    const char *search_best_move(int *flat_board, bool playing_white, int current_ply)
    {
        static char output_move[32];
        if (!THREAD_DATA) THREAD_DATA=new ThreadData[NUM_THREADS];

        BoardState root_state;
        init_board_from_array(root_state, flat_board, playing_white);
        { std::lock_guard<std::mutex> lk(GAME_HISTORY_MUTEX); GAME_HISTORY[root_state.hash]++; }

        double TIME_LIMIT = current_ply<=8 ? 2.0 : current_ply<=30 ? 2.5 : 1.6;

        reset_thread_data();
        STOP_SEARCH.store(false,std::memory_order_relaxed);
        GLOBAL_BEST_MOVE.store(0,std::memory_order_relaxed);
        GLOBAL_BEST_SCORE.store(playing_white?-1000000000:1000000000,std::memory_order_relaxed);

        std::vector<uint32_t> legal;
        generate_legal_moves(root_state,playing_white,legal);
        if (legal.empty()) { std::strcpy(output_move,"NONE"); return output_move; }
        if (legal.size()==1) {
            auto mv=format_move_str(legal[0]);
            std::strcpy(output_move,mv.c_str()); return output_move;
        }

        auto start_t=Clock::now();
        uint32_t best_move_so_far=legal[0];
        int best_val_so_far=0;

        // Launch helper threads (Lazy SMP)
        std::vector<std::thread> helpers;
        helpers.reserve(NUM_THREADS-1);
        for (int tid=1;tid<NUM_THREADS;++tid)
        {
            helpers.emplace_back([tid,&root_state,playing_white,start_t,TIME_LIMIT]()
            {
                pin_thread_to_core(tid);
                ThreadData &td=THREAD_DATA[tid];
                BoardState st=root_state;
                std::unordered_map<uint64_t,int> local_rep;
                int start_depth=1+(tid%8);

                for (int d=start_depth;d<64;++d) {
                    if (STOP_SEARCH.load(std::memory_order_relaxed)) return;
                    try {
                        std::vector<uint32_t> moves;
                        generate_legal_moves(st,playing_white,moves);
                        if (moves.empty()) return;

                        uint32_t tt_mv=0; int ts=0,tf=0;
                        tt_probe(st.hash,d,0,ts,tf,tt_mv);
                        std::sort(moves.begin(),moves.end(),[&](uint32_t a,uint32_t b){
                            return score_move(a,st,0,tt_mv,td)>score_move(b,st,0,tt_mv,td);
                        });

                        int best_v=playing_white?-1000000000:1000000000;
                        uint32_t local_best=moves[0];
                        int la=-1000000000,lb=1000000000;

                        for (uint32_t m:moves) {
                            if (STOP_SEARCH.load(std::memory_order_relaxed)) return;
                            UndoInfo ui; make_move(st,m,ui);
                            local_rep[st.hash]++;
                            int val=minimax(st,d-1,la,lb,!playing_white,1,start_t,
                                            TIME_LIMIT*0.95,true,td,local_rep);
                            local_rep[st.hash]--;
                            unmake_move(st,ui);
                            if (playing_white){if(val>best_v){best_v=val;local_best=m;} if(val>la)la=val;}
                            else              {if(val<best_v){best_v=val;local_best=m;} if(val<lb)lb=val;}
                        }
                        { std::lock_guard<std::mutex> lk(GLOBAL_BEST_MUTEX);
                          int cur=GLOBAL_BEST_SCORE.load(std::memory_order_relaxed);
                          bool better=playing_white?(best_v>cur):(best_v<cur);
                          if (better){GLOBAL_BEST_SCORE.store(best_v,std::memory_order_relaxed);
                                      GLOBAL_BEST_MOVE.store(local_best,std::memory_order_relaxed);}
                        }
                        if (std::abs(best_v)>90000) return;
                    } catch(...){ return; }
                }
            });
        }

        // Master thread with aspiration windows
        {
            pin_thread_to_core(0);
            ThreadData &td=THREAD_DATA[0];
            std::unordered_map<uint64_t,int> local_rep;

            for (int d=1;d<64;++d)
            {
                if (STOP_SEARCH.load(std::memory_order_relaxed)) break;
                try {
                    // Aspiration window
                    int alpha_asp = (d>=4) ? best_val_so_far-ASP_WINDOW : -1000000000;
                    int beta_asp  = (d>=4) ? best_val_so_far+ASP_WINDOW :  1000000000;

                    // Sort: TT best first
                    { uint32_t tt_mv=0; int ts=0,tf=0;
                      tt_probe(root_state.hash,d,0,ts,tf,tt_mv);
                      if (tt_mv) { auto it=std::find(legal.begin(),legal.end(),tt_mv);
                                   if(it!=legal.end()){legal.erase(it);legal.insert(legal.begin(),tt_mv);} } }

                    uint32_t local_best=0;
                    int local_best_val=playing_white?-1000000000:1000000000;

                    // Aspiration re-search loop
                    while (true)
                    {
                        int la=alpha_asp, lb=beta_asp;
                        local_best_val=playing_white?-1000000000:1000000000;
                        local_best=0;

                        for (uint32_t m:legal)
                        {
                            double elapsed=std::chrono::duration<double>(Clock::now()-start_t).count();
                            if (elapsed>TIME_LIMIT*0.90||STOP_SEARCH.load(std::memory_order_relaxed))
                                throw std::runtime_error("stop");

                            BoardState st=root_state;
                            UndoInfo ui; make_move(st,m,ui);
                            local_rep[st.hash]++;
                            int val=minimax(st,d-1,la,lb,!playing_white,1,start_t,
                                            TIME_LIMIT*0.90,true,td,local_rep);
                            local_rep[st.hash]--;
                            unmake_move(st,ui);

                            if (playing_white){if(val>local_best_val){local_best_val=val;local_best=m;} if(val>la)la=val;}
                            else              {if(val<local_best_val){local_best_val=val;local_best=m;} if(val<lb)lb=val;}
                        }

                        // Check if aspiration window failed
                        if (d>=4&&local_best_val<=alpha_asp) { alpha_asp-=ASP_WINDOW*4; continue; }
                        if (d>=4&&local_best_val>=beta_asp)  { beta_asp +=ASP_WINDOW*4; continue; }
                        break; // window OK
                    }

                    if (local_best) {
                        best_move_so_far=local_best;
                        best_val_so_far=local_best_val;
                        { std::lock_guard<std::mutex> lk(GLOBAL_BEST_MUTEX);
                          int cur=GLOBAL_BEST_SCORE.load(std::memory_order_relaxed);
                          bool better=playing_white?(local_best_val>cur):(local_best_val<cur);
                          if(better){GLOBAL_BEST_SCORE.store(local_best_val,std::memory_order_relaxed);
                                     GLOBAL_BEST_MOVE.store(local_best,std::memory_order_relaxed);}
                        }
                        auto it=std::find(legal.begin(),legal.end(),best_move_so_far);
                        if(it!=legal.end()){legal.erase(it);legal.insert(legal.begin(),best_move_so_far);}
                    }
                    if (std::abs(best_val_so_far)>90000) break;
                } catch(...){ break; }
            }
        }

        STOP_SEARCH.store(true,std::memory_order_relaxed);
        for (auto &t:helpers) t.join();

        uint32_t gmv=GLOBAL_BEST_MOVE.load(std::memory_order_relaxed);
        int gsc=GLOBAL_BEST_SCORE.load(std::memory_order_relaxed);
        bool gbetter=playing_white?(gsc>best_val_so_far):(gsc<best_val_so_far);
        if (gmv&&gbetter) best_move_so_far=gmv;

        bool valid=false;
        for (uint32_t m:legal) if(m==best_move_so_far){valid=true;break;}
        if (!valid) best_move_so_far=legal[0];

        auto mv=format_move_str(best_move_so_far);
        std::strcpy(output_move,mv.c_str());
        return output_move;
    }
}

// ---------------------------------------------------------------------------
// Main benchmark
// ---------------------------------------------------------------------------
int main()
{
    if (!THREAD_DATA) THREAD_DATA=new ThreadData[NUM_THREADS];

    int board[36]={
        2,3,4,5,3,2,
        1,1,1,1,1,1,
        0,0,0,0,0,0,
        0,0,0,0,0,0,
        6,6,6,6,6,6,
        7,8,9,10,8,7
    };

    std::cout<<"============================\n";
    std::cout<<"C++ Engine (Max Performance)\n";
    std::cout<<"============================\n";
    std::cout<<"Mode:                  "<<(USER_THREAD_COUNT==0?"auto-detect":"manual")<<"\n";
    std::cout<<"Threads actually used: "<<NUM_THREADS<<"\n";
    std::cout<<"Optimizations:\n";
    std::cout<<"  + Fast incremental unmake (no full rebuild)\n";
    std::cout<<"  + Incremental eval (material+PST updated per move)\n";
    std::cout<<"  + Aspiration windows\n";
    std::cout<<"  + Futility pruning\n";
    std::cout<<"  + Check extensions\n";
    std::cout<<"  + TT prefetch\n";
    std::cout<<"  + Flat PST arrays (cache-friendly O(1) lookup)\n";
    std::cout<<"  + Lazy SMP ("<<NUM_THREADS<<" threads)\n";
    std::cout<<"  + Lock-free atomic TT ("<<(TT_SIZE*16/1024/1024)<<"MB)\n";
    std::cout<<"  + Per-thread killer/history (no false sharing)\n";
    std::cout<<"  + CPU affinity pinning\n";
    std::cout<<"============================\n";

    auto start=Clock::now();
    const char *move=search_best_move(board,true,0);
    double t=std::chrono::duration<double>(Clock::now()-start).count();

    uint64_t total_nodes=0,total_cuts=0,total_nmp=0,total_lmr=0,total_fut=0;
    for(int i=0;i<NUM_THREADS;++i){
        total_nodes+=THREAD_DATA[i].nodes;
        total_cuts +=THREAD_DATA[i].cutoffs;
        total_nmp  +=THREAD_DATA[i].nmp_cutoffs;
        total_lmr  +=THREAD_DATA[i].lmr_reductions;
        total_fut  +=THREAD_DATA[i].futility_prunes;
    }

    std::cout<<"Best Move:             "<<move<<"\n";
    std::cout<<"Total Nodes:           "<<total_nodes<<"\n";
    std::cout<<"Time:                  "<<t<<" sec\n";
    if(t>0) std::cout<<"NPS:                   "<<(long long)(total_nodes/t)<<"\n";
    std::cout<<"Cutoffs:               "<<total_cuts<<"\n";
    std::cout<<"NMP cutoffs:           "<<total_nmp<<"\n";
    std::cout<<"LMR reductions:        "<<total_lmr<<"\n";
    std::cout<<"Futility prunes:       "<<total_fut<<"\n";
    return 0;
}