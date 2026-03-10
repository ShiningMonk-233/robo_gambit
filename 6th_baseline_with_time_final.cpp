/*
RoboGambit 2025-26 — Task 1: Autonomous Game Engine
Organised by Aries and Robotics Club, IIT Delhi

=======================================================
ULTIMATE INTEGRATED ENGINE
Features Active:
- Make/Unmake (No Copies)
- Zobrist Graveyard + TT Mate Fixes
- Null Move Pruning (NMP)
- Late Move Reductions (LMR)
- Static Exchange Eval (SEE)
- Dynamic Pawn/Graveyard Eval Scaling
=======================================================
*/

#include <iostream>
#include <vector>
#include <tuple>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <cstring>
using namespace std;
#include <chrono>

// ---------------------------------------------------------------------------
// Constants & Trackers
// ---------------------------------------------------------------------------

const int EMPTY = 0;
const int BOARD_SIZE = 6;

double time_now(){
    using namespace chrono;
    return duration<double>(
        steady_clock::now().time_since_epoch()).count();
}

struct Stats {
    long long nodes = 0;
    long long cutoffs = 0;
    int depth_reached = 0;
    double time_spent = 0.0;
    double eval_score = 0.0;
    long long nps = 0;
    string pv = "";
    long long nmp_cutoffs = 0;
    long long lmr_reductions = 0;
    long long lmr_researches = 0;
};

Stats STATS;

const int WHITE_PAWN = 1;
const int WHITE_KNIGHT = 2;
const int WHITE_BISHOP = 3;
const int WHITE_QUEEN = 4;
const int WHITE_KING = 5;

const int BLACK_PAWN = 6;
const int BLACK_KNIGHT = 7;
const int BLACK_BISHOP = 8;
const int BLACK_QUEEN = 9;
const int BLACK_KING = 10;

unordered_set<int> WHITE_PIECES = {
    WHITE_PAWN, WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN, WHITE_KING
};

unordered_set<int> BLACK_PIECES = {
    BLACK_PAWN, BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN, BLACK_KING
};

unordered_map<int,int> PIECE_VALUES = {
    {WHITE_PAWN,100},
    {WHITE_KNIGHT,300},
    {WHITE_BISHOP,320},
    {WHITE_QUEEN,900},
    {WHITE_KING,20000},

    {BLACK_PAWN,-100},
    {BLACK_KNIGHT,-300},
    {BLACK_BISHOP,-320},
    {BLACK_QUEEN,-900},
    {BLACK_KING,-20000}
};

unordered_map<int,char> COL_TO_FILE = {
    {0,'A'}, {1,'B'}, {2,'C'}, {3,'D'}, {4,'E'}, {5,'F'}
};

unordered_map<char,int> FILE_TO_COL = {
    {'A',0}, {'B',1}, {'C',2}, {'D',3}, {'E',4}, {'F',5}
};

// ---------------------------------------------------------------------------
// Pruning Constants (NMP & LMR)
// ---------------------------------------------------------------------------

const int LMR_MIN_MOVE_INDEX = 4;
const int LMR_MIN_DEPTH = 3;

const int NMP_MIN_DEPTH = 3;
const int NMP_BASE_R = 2;
const bool NMP_ADAPTIVE = true;
const int NMP_MARGIN = 60;
const int NMP_MINOR_THRESHOLD = 320;

// ---------------------------------------------------------------------------
// Zobrist Hashing & Transposition Table
// ---------------------------------------------------------------------------
mt19937_64 rng(42);

uint64_t rand64(){
    return rng();
}

uint64_t ZOBRIST_TABLE[11][6][6];
uint64_t ZOBRIST_BLACK_TO_MOVE;

unordered_map<int, vector<uint64_t>> ZOBRIST_GRAVEYARD = {
    {WHITE_QUEEN,  vector<uint64_t>(2)},
    {WHITE_BISHOP, vector<uint64_t>(3)},
    {WHITE_KNIGHT, vector<uint64_t>(3)},
    {BLACK_QUEEN,  vector<uint64_t>(2)},
    {BLACK_BISHOP, vector<uint64_t>(3)},
    {BLACK_KNIGHT, vector<uint64_t>(3)}
};
void init_zobrist(){

    for(int p=0;p<11;p++)
        for(int r=0;r<6;r++)
            for(int c=0;c<6;c++)
                ZOBRIST_TABLE[p][r][c] = rand64();

    ZOBRIST_BLACK_TO_MOVE = rand64();

    for(auto &it : ZOBRIST_GRAVEYARD)
        for(auto &v : it.second)
            v = rand64();
}




// ---------------------------------------------------------------------------
// Move Struct
// ---------------------------------------------------------------------------
struct Move{
    int piece;
    int sr,sc;
    int dr,dc;
    int promo;

    Move(int p=0,int s1=0,int s2=0,int d1=0,int d2=0,int pr=0){
        piece=p;
        sr=s1;
        sc=s2;
        dr=d1;
        dc=d2;
        promo=pr;
    }

    bool operator==(const Move& o) const{
        return piece==o.piece &&
               sr==o.sr && sc==o.sc &&
               dr==o.dr && dc==o.dc &&
               promo==o.promo;
    }

    // Match Python's m[:5] killer comparison (ignores promo)
    bool eq5(const Move& o) const{
        return piece==o.piece &&
               sr==o.sr && sc==o.sc &&
               dr==o.dr && dc==o.dc;
    }
};

struct TTEntry{
    int depth;
    double value;
    int flag;
    Move best_move;
};

unordered_map<uint64_t,TTEntry> TRANSPOSITION_TABLE_NEW;
unordered_map<uint64_t,TTEntry> TRANSPOSITION_TABLE_OLD;
Move KILLER_MOVES[64][2];
int HISTORY_TABLE[11][6][6];

const int TT_EXACT = 0;
const int TT_LOWER = 1;
const int TT_UPPER = 2;

const int MATE_VALUE = 99999;

unordered_map<uint64_t,int> GAME_HISTORY;

// ---------------------------------------------------------------------------
// reset_game
// ---------------------------------------------------------------------------

void reset_game(){

    GAME_HISTORY.clear();

    for(int i=0;i<64;i++){
    KILLER_MOVES[i][0] = Move();
    KILLER_MOVES[i][1] = Move();
}
}

// ---------------------------------------------------------------------------
// Mate score helpers
// ---------------------------------------------------------------------------

double store_mate_score(int s,int p){

    if(s > 90000) return s + p;
    if(s < -90000) return s - p;

    return s;
}

double retrieve_mate_score(int s,int p){

    if(s > 90000) return s - p;
    if(s < -90000) return s + p;

    return s;
}

// ---------------------------------------------------------------------------
// get_board_hash
// ---------------------------------------------------------------------------

uint64_t get_board_hash(vector<vector<int>>& board,bool playing_white){

    uint64_t h = 0;

    unordered_map<int,int> cc = {
        {WHITE_QUEEN,0},
        {WHITE_BISHOP,0},
        {WHITE_KNIGHT,0},
        {BLACK_QUEEN,0},
        {BLACK_BISHOP,0},
        {BLACK_KNIGHT,0}
    };

    for(int r=0;r<6;r++){
        for(int c=0;c<6;c++){

            int p = board[r][c];

            if(p != EMPTY){

                h ^= ZOBRIST_TABLE[p][r][c];

                if(cc.count(p))
                    cc[p]++;
            }
        }
    }

    if(!playing_white)
        h ^= ZOBRIST_BLACK_TO_MOVE;

    unordered_map<int,int> ic = {
        {WHITE_QUEEN,1},
        {WHITE_BISHOP,2},
        {WHITE_KNIGHT,2},
        {BLACK_QUEEN,1},
        {BLACK_BISHOP,2},
        {BLACK_KNIGHT,2}
    };

    for(auto &it : ic){

        int piece = it.first;
        int init = it.second;

        int miss = init - cc[piece];

        if(miss > 0)
            h ^= ZOBRIST_GRAVEYARD[piece][miss];
    }

    return h;
}

// ---------------------------------------------------------------------------
// Coordinate helpers
// ---------------------------------------------------------------------------
string idx_to_cell(int row, int col){
    return string(1, COL_TO_FILE[col]) + to_string(row + 1);
}

bool in_bounds(int row, int col){
    return 0 <= row && row < BOARD_SIZE && 0 <= col && col < BOARD_SIZE;
}

vector<pair<int,int>> _DIAG = {
    {-1,-1},{-1,1},{1,-1},{1,1}
};

vector<pair<int,int>> _ORTHO = {
    {-1,0},{1,0},{0,-1},{0,1}
};

vector<pair<int,int>> _KNIGHT_JUMPS = {
    {-2,-1},{-2,1},{-1,-2},{-1,2},
    {1,-2},{1,2},{2,-1},{2,1}
};

bool is_white(int piece){
    return WHITE_PIECES.count(piece);
}

bool is_black(int piece){
    return BLACK_PIECES.count(piece);
}

bool same_side(int p1, int p2){
    return (is_white(p1) && is_white(p2)) || (is_black(p1) && is_black(p2));
}

// ---------------------------------------------------------------------------
// Move Generation & Promotion
// ---------------------------------------------------------------------------
vector<int> get_available_promotions(vector<vector<int>>& board, bool playing_white){

    unordered_map<int,int> initial_counts = {
        {WHITE_QUEEN,1},
        {WHITE_BISHOP,2},
        {WHITE_KNIGHT,2},
        {BLACK_QUEEN,1},
        {BLACK_BISHOP,2},
        {BLACK_KNIGHT,2}
    };

    unordered_map<int,int> current_counts;
    for(auto &it : initial_counts)
        current_counts[it.first] = 0;

    for(int r=0;r<BOARD_SIZE;r++){
        for(int c=0;c<BOARD_SIZE;c++){
            int p = board[r][c];
            if(current_counts.count(p))
                current_counts[p]++;
        }
    }

    vector<int> available;

    vector<int> targets = playing_white ?
        vector<int>{WHITE_QUEEN,WHITE_BISHOP,WHITE_KNIGHT} :
        vector<int>{BLACK_QUEEN,BLACK_BISHOP,BLACK_KNIGHT};

    for(int p : targets){
        for(int i=0;i<initial_counts[p]-current_counts[p];i++)
            available.push_back(p);
    }

    return available;
}

vector<tuple<int,int,int,int,int,int>> get_pawn_moves(
    vector<vector<int>>& board,int row,int col,int piece){

    vector<tuple<int,int,int,int,int,int>> moves;

    bool is_w = is_white(piece);
    int direction = is_w ? 1 : -1;
    int promotion_rank = is_w ? 5 : 0;

    auto add_move = [&](int nr,int nc){

        if(nr == promotion_rank){
            auto promotions = get_available_promotions(board,is_w);
            if(promotions.empty())
                return;

            for(int promo_piece : promotions)
                moves.push_back({piece,row,col,nr,nc,promo_piece});
        }
        else{
            moves.push_back({piece,row,col,nr,nc,-1});
        }
    };

    int new_row = row + direction;

    if(in_bounds(new_row,col) && board[new_row][col] == EMPTY)
        add_move(new_row,col);

    for(int dc : {-1,1}){
        int new_col = col + dc;

        if(in_bounds(new_row,new_col)){
            int target = board[new_row][new_col];

            if(target != EMPTY && !same_side(piece,target))
                add_move(new_row,new_col);
        }
    }

    return moves;
}

vector<tuple<int,int,int,int,int,int>> get_knight_moves(
    vector<vector<int>>& board,int row,int col,int piece){

    vector<tuple<int,int,int,int,int,int>> moves;

    for(auto [dr,dc] : _KNIGHT_JUMPS){

        int nr = row + dr;
        int nc = col + dc;

        if(in_bounds(nr,nc) &&
           (board[nr][nc] == EMPTY ||
            !same_side(piece,board[nr][nc])))
        {
            moves.push_back({piece,row,col,nr,nc,-1});
        }
    }

    return moves;
}

vector<tuple<int,int,int,int,int,int>> get_sliding_moves(
    vector<vector<int>>& board,
    int row,int col,
    int piece,
    vector<pair<int,int>>& directions){

    vector<tuple<int,int,int,int,int,int>> moves;

    for(auto [dr,dc] : directions){

        int nr = row + dr;
        int nc = col + dc;

        while(in_bounds(nr,nc)){

            int target = board[nr][nc];

            if(target == EMPTY){
                moves.push_back({piece,row,col,nr,nc,-1});
            }
            else if(!same_side(piece,target)){
                moves.push_back({piece,row,col,nr,nc,-1});
                break;
            }
            else{
                break;
            }

            nr += dr;
            nc += dc;
        }
    }

    return moves;
}

vector<tuple<int,int,int,int,int,int>> get_king_moves(
    vector<vector<int>>& board,int row,int col,int piece){

    vector<tuple<int,int,int,int,int,int>> moves;

    for(int dr=-1;dr<=1;dr++){
        for(int dc=-1;dc<=1;dc++){

            if(dr==0 && dc==0)
                continue;

            int nr = row + dr;
            int nc = col + dc;

            if(in_bounds(nr,nc) &&
               (board[nr][nc] == EMPTY ||
                !same_side(piece,board[nr][nc])))
            {
                moves.push_back({piece,row,col,nr,nc,-1});
            }
        }
    }

    return moves;
}

// ---------------------------------------------------------------------------
// MOVE_GENERATORS equivalent (dispatcher)
// ---------------------------------------------------------------------------
vector<tuple<int,int,int,int,int,int>> generate_piece_moves(
    vector<vector<int>>& board,int row,int col){

    int piece = board[row][col];

    if(piece == WHITE_PAWN || piece == BLACK_PAWN)
        return get_pawn_moves(board,row,col,piece);

    if(piece == WHITE_KNIGHT || piece == BLACK_KNIGHT)
        return get_knight_moves(board,row,col,piece);

    if(piece == WHITE_BISHOP || piece == BLACK_BISHOP)
        return get_sliding_moves(board,row,col,piece,_DIAG);

    if(piece == WHITE_QUEEN || piece == BLACK_QUEEN){
        vector<pair<int,int>> dirs = _DIAG;
        dirs.insert(dirs.end(),_ORTHO.begin(),_ORTHO.end());
        return get_sliding_moves(board,row,col,piece,dirs);
    }

    if(piece == WHITE_KING || piece == BLACK_KING)
        return get_king_moves(board,row,col,piece);

    return {};
}

// ---------------------------------------------------------------------------
// Attack Detection
// ---------------------------------------------------------------------------
bool _is_attacked(vector<vector<int>>& board,int kr,int kc,bool by_white){

    for(auto [dr,dc] : _ORTHO){
        int r = kr + dr;
        int c = kc + dc;
        while(in_bounds(r,c)){
            int p = board[r][c];
            if(p != EMPTY){
                if((by_white && p == WHITE_QUEEN) || (!by_white && p == BLACK_QUEEN))
                    return true;
                break;
            }
            r += dr;
            c += dc;
        }
    }

    for(auto [dr,dc] : _DIAG){
        int r = kr + dr;
        int c = kc + dc;
        while(in_bounds(r,c)){
            int p = board[r][c];
            if(p != EMPTY){
                if((by_white && (p == WHITE_BISHOP || p == WHITE_QUEEN)) ||
                   (!by_white && (p == BLACK_BISHOP || p == BLACK_QUEEN)))
                    return true;
                break;
            }
            r += dr;
            c += dc;
        }
    }

    for(auto [dr,dc] : _KNIGHT_JUMPS){
        int r = kr + dr;
        int c = kc + dc;
        if(in_bounds(r,c)){
            int p = board[r][c];
            if((by_white && p == WHITE_KNIGHT) || (!by_white && p == BLACK_KNIGHT))
                return true;
        }
    }

    int pawn_dr = by_white ? -1 : 1;
    for(int dc : {-1,1}){
        int r = kr + pawn_dr;
        int c = kc + dc;
        if(in_bounds(r,c)){
            int p = board[r][c];
            if((by_white && p == WHITE_PAWN) || (!by_white && p == BLACK_PAWN))
                return true;
        }
    }

    for(int dr=-1;dr<=1;dr++){
        for(int dc=-1;dc<=1;dc++){
            if(dr==0 && dc==0) continue;
            int r = kr + dr;
            int c = kc + dc;
            if(in_bounds(r,c)){
                int p = board[r][c];
                if((by_white && p == WHITE_KING) || (!by_white && p == BLACK_KING))
                    return true;
            }
        }
    }

    return false;
}

bool is_in_check(vector<vector<int>>& board,bool checking_white){

    int our_king = checking_white ? WHITE_KING : BLACK_KING;

    pair<int,int> king_pos = {-1,-1};

    for(int r=0;r<6;r++){
        for(int c=0;c<6;c++){
            if(board[r][c] == our_king){
                king_pos = {r,c};
                break;
            }
        }
    }

    if(king_pos.first == -1)
        return false;

    return _is_attacked(board,king_pos.first,king_pos.second,!checking_white);
}


// ---------------------------------------------------------------------------
// Make / Unmake
// ---------------------------------------------------------------------------
int make_move(vector<vector<int>>& board,const Move& m){

    int captured = board[m.dr][m.dc];

    board[m.sr][m.sc] = EMPTY;
    board[m.dr][m.dc] = (m.promo > 0) ? m.promo : m.piece;

    return captured;
}

void unmake_move(vector<vector<int>>& board,const Move& m,int captured){

    board[m.sr][m.sc] = m.piece;
    board[m.dr][m.dc] = captured;
}

// ---------------------------------------------------------------------------
// Get All Legal Moves
// ---------------------------------------------------------------------------
vector<Move> get_all_moves(vector<vector<int>>& board,bool playing_white){

    vector<Move> pseudo;

    for(int r=0;r<6;r++){
        for(int c=0;c<6;c++){

            int piece = board[r][c];

            if(piece != EMPTY && is_white(piece) == playing_white){

                auto generated = generate_piece_moves(board,r,c);

                for(auto &t : generated){

                    Move m;
                    m.piece = get<0>(t);
                    m.sr = get<1>(t);
                    m.sc = get<2>(t);
                    m.dr = get<3>(t);
                    m.dc = get<4>(t);
                    m.promo = get<5>(t);

                    pseudo.push_back(m);
                }
            }
        }
    }

    int our_king = playing_white ? WHITE_KING : BLACK_KING;

    pair<int,int> king_pos = {-1,-1};

    for(int r=0;r<6;r++)
        for(int c=0;c<6;c++)
            if(board[r][c] == our_king)
                king_pos = {r,c};

    if(king_pos.first == -1)
        return {};

    vector<Move> legal;

    for(auto &m : pseudo){

        int captured = make_move(board,m);

        int kr = (m.piece == our_king) ? m.dr : king_pos.first;
        int kc = (m.piece == our_king) ? m.dc : king_pos.second;

        if(!_is_attacked(board,kr,kc,!playing_white))
            legal.push_back(m);

        unmake_move(board,m,captured);
    }

    return legal;
}

// ---------------------------------------------------------------------------
// Move Formatting
// ---------------------------------------------------------------------------
string format_move(int p,int sr,int sc,int dr,int dc,int promo=0){

    string s = to_string(p) + ":" + idx_to_cell(sr,sc) + "->" + idx_to_cell(dr,dc);

    if(promo > 0)
        s += "=" + to_string(promo);

    return s;
}

// ---------------------------------------------------------------------------
// Evaluation & PSTs
// ---------------------------------------------------------------------------
int PST_KNIGHT[6][6]={
{-20,-10,-10,-10,-10,-20},
{-10,5,10,10,5,-10},
{-10,10,20,20,10,-10},
{-10,10,20,20,10,-10},
{-10,5,10,10,5,-10},
{-20,-10,-10,-10,-10,-20}
};

int PST_BISHOP[6][6]={
{-10,-5,-5,-5,-5,-10},
{-5,5,10,10,5,-5},
{-5,10,15,15,10,-5},
{-5,10,15,15,10,-5},
{-5,5,10,10,5,-5},
{-10,-5,-5,-5,-5,-10}
};

int PST_PAWN_WHITE[6][6]={
{0,0,0,0,0,0},
{0,0,0,0,0,0},
{10,10,15,15,10,10},
{20,20,25,25,20,20},
{30,30,40,40,30,30},
{0,0,0,0,0,0}
};

int PST_QUEEN[6][6]={
{-10,-5,-5,-5,-5,-10},
{-5,0,0,0,0,-5},
{-5,0,5,5,0,-5},
{-5,0,5,5,0,-5},
{-5,0,0,0,0,-5},
{-10,-5,-5,-5,-5,-10}
};

int PST_KING_WHITE[6][6]={
{20,20,10,10,20,20},
{0,0,0,0,0,0},
{-10,-20,-20,-20,-20,-10},
{-20,-30,-40,-40,-30,-20},
{-30,-40,-50,-50,-40,-30},
{-40,-50,-60,-60,-50,-40}
};

int PST_PAWN_BLACK[6][6];
int PST_KING_BLACK[6][6];

void init_black_tables(){
    for(int r=0;r<6;r++)
        for(int c=0;c<6;c++){
            PST_PAWN_BLACK[r][c] = PST_PAWN_WHITE[5-r][c];
            PST_KING_BLACK[r][c] = PST_KING_WHITE[5-r][c];
        }
}

int get_pst_value(int p,int r,int c){

    if(p == WHITE_KNIGHT || p == BLACK_KNIGHT) return PST_KNIGHT[r][c];
    if(p == WHITE_BISHOP || p == BLACK_BISHOP) return PST_BISHOP[r][c];
    if(p == WHITE_QUEEN || p == BLACK_QUEEN) return PST_QUEEN[r][c];
    if(p == WHITE_PAWN) return PST_PAWN_WHITE[r][c];
    if(p == BLACK_PAWN) return PST_PAWN_BLACK[r][c];
    if(p == WHITE_KING) return PST_KING_WHITE[r][c];
    if(p == BLACK_KING) return PST_KING_BLACK[r][c];

    return 0;
}

// ---------------------------------------------------------------------------
// Evaluation & PSTs
// ---------------------------------------------------------------------------
double evaluate(vector<vector<int>>& board){

    double score = 0.0;

    bool wq_present = false;
    bool bq_present = false;

    for(int r=0;r<6;r++)
        for(int c=0;c<6;c++){
            if(board[r][c] == WHITE_QUEEN) wq_present = true;
            if(board[r][c] == BLACK_QUEEN) bq_present = true;
        }

    int wq_missing = wq_present ? 0 : 1;
    int bq_missing = bq_present ? 0 : 1;

    for(int r=0;r<6;r++){
        for(int c=0;c<6;c++){

            int p = board[r][c];

            if(p != EMPTY){

                double m_score = PIECE_VALUES[p];
                int pst = get_pst_value(p,r,c);

                if(p == WHITE_PAWN){

                    bool passed = true;

                    for(int rr=r+1; rr<6; rr++){
                        if(board[rr][c] == BLACK_PAWN){
                            passed = false;
                            break;
                        }
                    }

                    if(passed){
                        if(r < 5 && BLACK_PIECES.count(board[r+1][c]))
                            m_score -= 40;

                        if(r == 4 && wq_missing == 1)
                            m_score += 120;
                    }
                }

                else if(p == BLACK_PAWN){

                    bool passed = true;

                    for(int rr=r-1; rr>=0; rr--){
                        if(board[rr][c] == WHITE_PAWN){
                            passed = false;
                            break;
                        }
                    }

                    if(passed){
                        if(r > 0 && WHITE_PIECES.count(board[r-1][c]))
                            m_score += 40;

                        if(r == 1 && bq_missing == 1)
                            m_score -= 120;
                    }
                }

                if(is_black(p))
                    score += (m_score - pst);
                else
                    score += (m_score + pst);
            }
        }
    }

    return score;
}


// ---------------------------------------------------------------------------
// Search Utilities (NMP, SEE, Ordering)
// ---------------------------------------------------------------------------
int _nmp_reduction(int depth){
    if(!NMP_ADAPTIVE) return NMP_BASE_R;
    return (depth <= 4) ? 2 : 3;
}

bool _nmp_is_safe(vector<vector<int>>& board,bool playing_white,double alpha,double beta){

    if(is_in_check(board,playing_white))
        return false;

    int wm = 0;
    int bm = 0;

    for(int r=0;r<BOARD_SIZE;r++){
        for(int c=0;c<BOARD_SIZE;c++){

            int p = board[r][c];

            if(p==WHITE_KNIGHT || p==WHITE_BISHOP || p==WHITE_QUEEN)
                wm += abs(PIECE_VALUES[p]);

            if(p==BLACK_KNIGHT || p==BLACK_BISHOP || p==BLACK_QUEEN)
                bm += abs(PIECE_VALUES[p]);
        }
    }

    if(wm < NMP_MINOR_THRESHOLD && bm < NMP_MINOR_THRESHOLD)
        return false;

    double static_eval = evaluate(board);

    if(playing_white)
        return static_eval >= beta + NMP_MARGIN;
    else
        return static_eval <= alpha - NMP_MARGIN;
}


// ---------------------------------------------------------------------------
// Static Exchange Evaluation
// ---------------------------------------------------------------------------
int static_exchange_evaluation(vector<vector<int>>& board,int sr,int sc,int dr,int dc){

    int piece_captured = board[dr][dc];

    if(piece_captured == EMPTY)
        return 0;

    int piece_moved = board[sr][sc];

    bool is_w = is_white(piece_moved);

    int enemies = 0;
    int allies = -1;

    auto tally = [&](int p){
        if(is_white(p) == is_w)
            allies++;
        else
            enemies++;
    };

    for(auto [r_dir,c_dir] : _ORTHO){

        int r = dr + r_dir;
        int c = dc + c_dir;

        while(in_bounds(r,c)){

            int p = board[r][c];

            if(p != EMPTY){

                if(p == WHITE_QUEEN || p == BLACK_QUEEN)
                    tally(p);

                break;
            }

            r += r_dir;
            c += c_dir;
        }
    }

    for(auto [r_dir,c_dir] : _DIAG){

        int r = dr + r_dir;
        int c = dc + c_dir;

        while(in_bounds(r,c)){

            int p = board[r][c];

            if(p != EMPTY){

                if(p==WHITE_BISHOP || p==BLACK_BISHOP ||
                   p==WHITE_QUEEN  || p==BLACK_QUEEN)
                    tally(p);

                break;
            }

            r += r_dir;
            c += c_dir;
        }
    }

    for(auto [r_dir,c_dir] : _KNIGHT_JUMPS){

        int r = dr + r_dir;
        int c = dc + c_dir;

        if(in_bounds(r,c)){

            int p = board[r][c];

            if(p==WHITE_KNIGHT || p==BLACK_KNIGHT)
                tally(p);
        }
    }

    for(int c_dir : {-1,1}){

        if(in_bounds(dr-1,dc+c_dir)){
            int p = board[dr-1][dc+c_dir];
            if(p == WHITE_PAWN) tally(p);
        }

        if(in_bounds(dr+1,dc+c_dir)){
            int p = board[dr+1][dc+c_dir];
            if(p == BLACK_PAWN) tally(p);
        }
    }

    for(int r_dir=-1;r_dir<=1;r_dir++){
        for(int c_dir=-1;c_dir<=1;c_dir++){

            if(r_dir==0 && c_dir==0)
                continue;

            int r = dr + r_dir;
            int c = dc + c_dir;

            if(in_bounds(r,c)){

                int p = board[r][c];

                if(p==WHITE_KING || p==BLACK_KING)
                    tally(p);
            }
        }
    }

    if(enemies > allies)
        return -abs(PIECE_VALUES[piece_captured]);

    return abs(PIECE_VALUES[piece_captured]);
}

// ---------------------------------------------------------------------------
// Move Ordering
// ---------------------------------------------------------------------------
int score_move_for_ordering(const Move& move, vector<vector<int>>& board, int ply, const Move* tt_move=nullptr){

    int p = move.piece;
    int sr = move.sr;
    int sc = move.sc;
    int dr = move.dr;
    int dc = move.dc;
    int promo = move.promo;

    int target = board[dr][dc];

    if(tt_move && *tt_move == move)
        return 2000000;

    if(target != EMPTY){

        int see_score = static_exchange_evaluation(board,sr,sc,dr,dc);

        if(see_score < 0)
            return 1000 + see_score;

        return 1000000 + (10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[p])) + see_score;
    }

    if(promo > 0)
        return 950000;

    int idx = min(ply,63);

    if(move.eq5(KILLER_MOVES[idx][0]))
        return 900000;

    if(move.eq5(KILLER_MOVES[idx][1]))
        return 800000;

    return min(HISTORY_TABLE[p][dr][dc],700000);
}

// ---------------------------------------------------------------------------
// Quiescence Search
// ---------------------------------------------------------------------------
double quiescence(vector<vector<int>>& board,double alpha,double beta,bool maximizing,
                  double start_t,double limit){

    if((STATS.nodes & 255) == 0 && (time_now() - start_t) > limit)
        throw runtime_error("Timeout");

    STATS.nodes++;

    double stand_pat = evaluate(board);

    if(maximizing){
        if(stand_pat >= beta)
            return beta;
        alpha = max(alpha,stand_pat);
    }
    else{
        if(stand_pat <= alpha)
            return alpha;
        beta = min(beta,stand_pat);
    }

    auto all_moves = get_all_moves(board,maximizing);

    vector<Move> captures;

    for(auto &m : all_moves){
        if(board[m.dr][m.dc] != EMPTY || m.promo > 0)
            captures.push_back(m);
    }

    sort(captures.begin(),captures.end(),
         [&](const Move& a,const Move& b){
             return score_move_for_ordering(a,board,0) >
                    score_move_for_ordering(b,board,0);
         });

    for(auto &m : captures){

        int captured = make_move(board,m);

        double val = quiescence(board,alpha,beta,!maximizing,start_t,limit);

        unmake_move(board,m,captured);

        if(maximizing){
            if(val > alpha)
                alpha = val;
            if(alpha >= beta)
                return beta;
        }
        else{
            if(val < beta)
                beta = val;
            if(beta <= alpha)
                return alpha;
        }
    }

    return maximizing ? alpha : beta;
}

// ---------------------------------------------------------------------------
// Minimax / AlphaBeta
// ---------------------------------------------------------------------------
double minimax(vector<vector<int>>& board,int depth,double alpha,double beta,
               bool maximizing,int ply,double start_t,double limit,
               bool null_move_allowed=true){

    uint64_t b_hash = get_board_hash(board,maximizing);

    if(GAME_HISTORY[b_hash] >= 2)
        return 0.0;

    double orig_alpha = alpha;
    Move tt_best_move;
    bool has_tt_move = false;

    // --- Transposition table lookup ---

    if(TRANSPOSITION_TABLE_NEW.count(b_hash)){

        TTEntry &entry = TRANSPOSITION_TABLE_NEW[b_hash];

        int tt_d = entry.depth;
        double tt_v = entry.value;
        int tt_f = entry.flag;

        tt_best_move = entry.best_move;
        has_tt_move = true;

        if(tt_d >= depth){

            double adj_v = retrieve_mate_score(tt_v,ply);

            if(tt_f == TT_EXACT)
                return adj_v;
            else if(tt_f == TT_LOWER)
                alpha = max(alpha,adj_v);
            else if(tt_f == TT_UPPER)
                beta = min(beta,adj_v);

            if(alpha >= beta)
                return adj_v;
        }
    }

    else if(TRANSPOSITION_TABLE_OLD.count(b_hash)){

        TTEntry &entry = TRANSPOSITION_TABLE_OLD[b_hash];

        int tt_d = entry.depth;
        double tt_v = entry.value;
        int tt_f = entry.flag;

        tt_best_move = entry.best_move;
        has_tt_move = true;

        if(tt_d >= depth){

            double adj_v = retrieve_mate_score(tt_v,ply);

            if(tt_f == TT_EXACT)
                return adj_v;
            else if(tt_f == TT_LOWER)
                alpha = max(alpha,adj_v);
            else if(tt_f == TT_UPPER)
                beta = min(beta,adj_v);

            if(alpha >= beta)
                return adj_v;
        }
    }

    if(depth == 0)
        return quiescence(board,alpha,beta,maximizing,start_t,limit);

    if((STATS.nodes & 255) == 0 && (time_now() - start_t) > limit)
        throw runtime_error("Timeout");

    STATS.nodes++;

    // --- Null Move Pruning ---

    if(null_move_allowed && depth >= NMP_MIN_DEPTH &&
       _nmp_is_safe(board,maximizing,alpha,beta)){

        int R = _nmp_reduction(depth);
        int null_depth = max(0,depth - R - 1);

        double null_score = minimax(board,null_depth,alpha,beta,!maximizing,
                                    ply+1,start_t,limit,false);

        if((maximizing && null_score >= beta) ||
           (!maximizing && null_score <= alpha)){

            STATS.nmp_cutoffs++;

            double cutoff_val = maximizing ? beta : alpha;

            TRANSPOSITION_TABLE_NEW[b_hash] =
                TTEntry{depth, store_mate_score(cutoff_val, ply),
                        maximizing ? TT_LOWER : TT_UPPER,
                        Move()};

            return cutoff_val;
        }
    }

    auto moves = get_all_moves(board,maximizing);

    if(moves.empty()){

        int our_king = maximizing ? WHITE_KING : BLACK_KING;

        pair<int,int> kp = {-1,-1};

        for(int r=0;r<6;r++)
            for(int c=0;c<6;c++)
                if(board[r][c] == our_king)
                    kp = {r,c};

        if(kp.first != -1 && _is_attacked(board,kp.first,kp.second,!maximizing))
            return maximizing ? -(MATE_VALUE - ply) : (MATE_VALUE - ply);

        return 0.0;
    }

    sort(moves.begin(),moves.end(),
         [&](const Move& a,const Move& b){
             return score_move_for_ordering(a,board,ply,
                    has_tt_move ? &tt_best_move : nullptr) >
                    score_move_for_ordering(b,board,ply,
                    has_tt_move ? &tt_best_move : nullptr);
         });

    double best_v = maximizing ? -1e18 : 1e18;
    Move best_move = moves[0];

    bool in_check_now = is_in_check(board,maximizing);

    for(int i=0;i<moves.size();i++){

        Move m = moves[i];

        int captured = make_move(board,m);

        bool is_capture = captured != EMPTY;
        bool is_promo = m.promo > 0;

        bool is_killer =
            (m.eq5(KILLER_MOVES[min(ply,63)][0]) ||
             m.eq5(KILLER_MOVES[min(ply,63)][1]));

        bool use_lmr =
            (i >= LMR_MIN_MOVE_INDEX &&
             depth >= LMR_MIN_DEPTH &&
             !is_capture &&
             !is_promo &&
             !in_check_now &&
             !is_killer);

        double val;

        if(use_lmr){

            int R = max(1,(int)(log(depth) * log(i+1) / 2));
            R = min(R,depth-2);

            STATS.lmr_reductions++;

            val = minimax(board,depth-1-R,alpha,alpha+1,!maximizing,
                          ply+1,start_t,limit,true);

            if((maximizing && val > alpha) ||
               (!maximizing && val < beta)){

                STATS.lmr_researches++;

                val = minimax(board,depth-1,alpha,beta,!maximizing,
                              ply+1,start_t,limit,true);
            }
        }
        else{

            val = minimax(board,depth-1,alpha,beta,!maximizing,
                          ply+1,start_t,limit,true);
        }

        unmake_move(board,m,captured);

        if(maximizing){
            if(val > best_v){
                best_v = val;
                best_move = m;
            }
            alpha = max(alpha,val);
        }
        else{
            if(val < best_v){
                best_v = val;
                best_move = m;
            }
            beta = min(beta,val);
        }

        if(beta <= alpha){

            int idx = min(ply,63);

            if(board[m.dr][m.dc] == EMPTY){

                if(!(m.eq5(KILLER_MOVES[idx][0]))){
                    KILLER_MOVES[idx][1] = KILLER_MOVES[idx][0];
                    Move km = m; km.promo = 0;
                    KILLER_MOVES[idx][0] = km;
                }

                HISTORY_TABLE[m.piece][m.dr][m.dc] += depth*depth;
            }

            STATS.cutoffs++;
            break;
        }
    }

    int flag = (best_v <= orig_alpha) ? TT_UPPER :
               (best_v >= beta) ? TT_LOWER : TT_EXACT;

    TRANSPOSITION_TABLE_NEW[b_hash] =
        TTEntry{depth, store_mate_score(best_v, ply), flag, best_move};

    return best_v;
}

// ------------------------------------------------------------
// Extract Principal Variation
// ------------------------------------------------------------
string extract_pv(vector<vector<int>> board,int depth,bool playing_white){

    vector<string> pv_moves;
    vector<vector<int>> current_board = board;
    bool current_white = playing_white;

    unordered_set<uint64_t> seen_hashes;

    for(int i=0;i<depth;i++){

        uint64_t b_hash = get_board_hash(current_board,current_white);

        if(seen_hashes.count(b_hash))
            break;

        seen_hashes.insert(b_hash);

        TTEntry* entry = nullptr;

        if(TRANSPOSITION_TABLE_NEW.count(b_hash))
            entry = &TRANSPOSITION_TABLE_NEW[b_hash];
        else if(TRANSPOSITION_TABLE_OLD.count(b_hash))
            entry = &TRANSPOSITION_TABLE_OLD[b_hash];

        if(!entry)
            break;

        Move tt_m = entry->best_move;

        if(tt_m.piece == 0)
            break;

        pv_moves.push_back(
            format_move(tt_m.piece,tt_m.sr,tt_m.sc,tt_m.dr,tt_m.dc,tt_m.promo)
        );

        make_move(current_board,tt_m);

        current_white = !current_white;
    }

    string result;

    for(size_t i=0;i<pv_moves.size();i++){
        result += pv_moves[i];
        if(i+1<pv_moves.size()) result += ", ";
    }

    return result;
}

string get_best_move(vector<vector<int>> board,bool playing_white=true){

    // Match Python: do NOT clear GAME_HISTORY here; accumulate across turns
    uint64_t curr_hash = get_board_hash(board,playing_white);

    GAME_HISTORY[curr_hash]++;

    if(TRANSPOSITION_TABLE_NEW.size() > 1750000){
        TRANSPOSITION_TABLE_OLD = TRANSPOSITION_TABLE_NEW;
        TRANSPOSITION_TABLE_NEW.clear();
    }

    int current_ply = 0;
    for(auto &p : GAME_HISTORY) current_ply += p.second;

    double TIME_LIMIT;

    if(current_ply <= 8) TIME_LIMIT = 2.0;
    else if(current_ply <= 30) TIME_LIMIT = 2.5;
    else TIME_LIMIT = 1.6;

    double start_t = time_now();

    STATS.nodes = 0;
    STATS.cutoffs = 0;
    STATS.nmp_cutoffs = 0;
    STATS.lmr_reductions = 0;
    STATS.lmr_researches = 0;

    // Match Python: reset killer moves each turn
    for(int i=0;i<64;i++){
        KILLER_MOVES[i][0] = Move();
        KILLER_MOVES[i][1] = Move();
    }

    vector<vector<int>> search_board = board;

    auto legal_moves = get_all_moves(search_board,playing_white);

    if(legal_moves.empty())
        return "";

    if(legal_moves.size()==1){

        STATS.time_spent = time_now() - start_t;
        STATS.depth_reached = 1;

        cout<<"Forced move played instantly\n";

        Move m = legal_moves[0];

        return format_move(m.piece,m.sr,m.sc,m.dr,m.dc,m.promo);
    }

    Move best_m_so_far = Move();
    double best_v_so_far = 0.0;
    int completed_depth = 0;

    for(int d=1; d<15; d++){

        sort(legal_moves.begin(),legal_moves.end(),
        [&](const Move& a,const Move& b){
            return score_move_for_ordering(a,search_board,0) >
                   score_move_for_ordering(b,search_board,0);
        });

        Move t_best_m;
        double t_best_v = playing_white ? -1e18 : 1e18;

        double loop_alpha = -1e18;
        double loop_beta  = 1e18;

        for(auto &m : legal_moves){

            if(time_now() - start_t > TIME_LIMIT*0.90)
                goto search_end;

            int captured = make_move(search_board,m);

            double val;

try{
    val = minimax(
        search_board,
        d-1,
        loop_alpha,
        loop_beta,
        !playing_white,
        1,
        start_t,
        TIME_LIMIT*0.90,
        true
    );
}
catch(...){
    goto search_end;
}

            unmake_move(search_board,m,captured);

            if(playing_white){
                if(val > t_best_v){
                    t_best_v = val;
                    t_best_m = m;
                }
                loop_alpha = max(loop_alpha,val);
            }
            else{
                if(val < t_best_v){
                    t_best_v = val;
                    t_best_m = m;
                }
                loop_beta = min(loop_beta,val);
            }
        }

        best_m_so_far = t_best_m;
        best_v_so_far = t_best_v;
        completed_depth = d;

        // Match Python: move best move to front for next iteration
        auto it = find(legal_moves.begin(), legal_moves.end(), best_m_so_far);
        if(it != legal_moves.end()){
            legal_moves.erase(it);
            legal_moves.insert(legal_moves.begin(), best_m_so_far);
        }

        if(abs(best_v_so_far) > 90000)
            break;
    }

search_end:

    STATS.time_spent = time_now() - start_t;
    STATS.eval_score = best_v_so_far;
    STATS.depth_reached = completed_depth;

    long long nps = STATS.time_spent > 0 ?
        (long long)(STATS.nodes / STATS.time_spent) : 0;

    string pv_str = extract_pv(search_board,completed_depth,playing_white);

    cout<<"Depth: "<<completed_depth
        <<" | Eval: "<<best_v_so_far
        <<" | Nodes: "<<STATS.nodes
        <<" | Cutoffs: "<<STATS.cutoffs
        <<" | NMP: "<<STATS.nmp_cutoffs
        <<" | NPS: "<<nps
        <<" | PV: "<<pv_str
        <<endl;

    STATS.nps = nps;
    STATS.pv = pv_str;

    if(best_m_so_far.piece==0)
        return "";

    // Match Python: decay history table each turn
    for(int p=0;p<11;p++)
        for(int r=0;r<6;r++)
            for(int c=0;c<6;c++)
                HISTORY_TABLE[p][r][c] /= 2;

    return format_move(
        best_m_so_far.piece,
        best_m_so_far.sr,
        best_m_so_far.sc,
        best_m_so_far.dr,
        best_m_so_far.dc,
        best_m_so_far.promo
    );
}
void print_board(const vector<vector<int>>& board){

    cout<<"Board:\n";

    for(int r=0;r<6;r++){
        for(int c=0;c<6;c++){
            cout<<board[r][c]<<" ";
        }
        cout<<endl;
    }

    cout<<endl;
}
int main(){

    init_black_tables();
    init_zobrist();
    memset(HISTORY_TABLE,0,sizeof(HISTORY_TABLE));

    vector<vector<int>> board = {
        {2,3,4,5,3,2},
        {1,1,1,1,1,1},
        {0,0,0,0,0,0},
        {0,0,0,0,0,0},
        {6,6,6,6,6,6},
        {7,8,9,10,8,7}
    };

    print_board(board);
    cout<<"Best move: "<<get_best_move(board,true)<<endl;

    return 0;
}

// -------------------------------------------------------
// TOURNAMENT MAIN (persistent loop) — uncomment to use
// -------------------------------------------------------
// int main(){
//     init_black_tables();
//     init_zobrist();
//     memset(HISTORY_TABLE, 0, sizeof(HISTORY_TABLE));
//     vector<vector<int>> board(6, vector<int>(6));
//     while(true){
//         for(int r = 0; r < 6; r++)
//             for(int c = 0; c < 6; c++)
//                 if(!(cin >> board[r][c])) return 0;
//         int white;
//         if(!(cin >> white)) return 0;
//         string move = get_best_move(board, (bool)white);
//         cout << move << "\n";
//         cout.flush();
//     }
//     return 0;
// }