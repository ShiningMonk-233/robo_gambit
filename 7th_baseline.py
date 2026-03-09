"""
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
"""

import numpy as np
import time
import random
import math
from typing import Optional

# ---------------------------------------------------------------------------
# Constants & Trackers
# ---------------------------------------------------------------------------
EMPTY = 0
BOARD_SIZE = 6

STATS = {
    "nodes": 0,
    "cutoffs": 0,
    "depth_reached": 0,
    "time_spent": 0.0,
    "eval_score": 0.0,
    "nps": 0,
    "pv": "",
    "nmp_cutoffs": 0,
    "lmr_reductions": 0,
    "lmr_researches": 0,
}

WHITE_PAWN, WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN, WHITE_KING = 1, 2, 3, 4, 5
BLACK_PAWN, BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN, BLACK_KING = 6, 7, 8, 9, 10

WHITE_PIECES = {WHITE_PAWN, WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN, WHITE_KING}
BLACK_PIECES = {BLACK_PAWN, BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN, BLACK_KING}

PIECE_VALUES = {
    WHITE_PAWN: 100, WHITE_KNIGHT: 300, WHITE_BISHOP: 320, WHITE_QUEEN: 900, WHITE_KING: 20000,
    BLACK_PAWN: -100, BLACK_KNIGHT: -300, BLACK_BISHOP: -320, BLACK_QUEEN: -900, BLACK_KING: -20000,
}

COL_TO_FILE = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F'}
FILE_TO_COL = {v: k for k, v in COL_TO_FILE.items()}

# ---------------------------------------------------------------------------
# Pruning Constants (NMP & LMR)
# ---------------------------------------------------------------------------
LMR_MIN_MOVE_INDEX = 4   
LMR_MIN_DEPTH      = 3   

NMP_MIN_DEPTH       = 4      
NMP_BASE_R          = 2
NMP_ADAPTIVE        = True   
NMP_MARGIN          = 60    
NMP_MINOR_THRESHOLD = 320

# ---------------------------------------------------------------------------
# Zobrist Hashing & Transposition Table
# ---------------------------------------------------------------------------
random.seed(42)
ZOBRIST_TABLE = [[[random.getrandbits(64) for _ in range(6)] for _ in range(6)] for _ in range(11)]
ZOBRIST_BLACK_TO_MOVE = random.getrandbits(64)

ZOBRIST_GRAVEYARD = {
    WHITE_QUEEN:  [random.getrandbits(64) for _ in range(2)],
    WHITE_BISHOP: [random.getrandbits(64) for _ in range(3)],
    WHITE_KNIGHT: [random.getrandbits(64) for _ in range(3)],
    BLACK_QUEEN:  [random.getrandbits(64) for _ in range(2)],
    BLACK_BISHOP: [random.getrandbits(64) for _ in range(3)],
    BLACK_KNIGHT: [random.getrandbits(64) for _ in range(3)],
}

TRANSPOSITION_TABLE_NEW = {}
TRANSPOSITION_TABLE_OLD = {}
KILLER_MOVES  = [[None, None] for _ in range(64)]
HISTORY_TABLE = np.zeros((11, 6, 6), dtype=int)

TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2
MATE_VALUE = 99999
GAME_HISTORY = {}

def reset_game():
    global GAME_HISTORY, KILLER_MOVES, HISTORY_TABLE
    GAME_HISTORY.clear()
    KILLER_MOVES[:] = [[None, None] for _ in range(64)]
    HISTORY_TABLE[:] = 0

def store_mate_score(s, p):
    return s + p if s > 90000 else s - p if s < -90000 else s

def retrieve_mate_score(s, p):
    return s - p if s > 90000 else s + p if s < -90000 else s

def get_board_hash(board: np.ndarray, playing_white: bool) -> int:
    h = 0
    cc = {WHITE_QUEEN: 0, WHITE_BISHOP: 0, WHITE_KNIGHT: 0,
          BLACK_QUEEN: 0, BLACK_BISHOP: 0, BLACK_KNIGHT: 0}
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != EMPTY:
                h ^= ZOBRIST_TABLE[p][r][c]
                if p in cc: cc[p] += 1
    if not playing_white:
        h ^= ZOBRIST_BLACK_TO_MOVE
    ic = {WHITE_QUEEN: 1, WHITE_BISHOP: 2, WHITE_KNIGHT: 2,
          BLACK_QUEEN: 1, BLACK_BISHOP: 2, BLACK_KNIGHT: 2}
    for piece, init in ic.items():
        miss = init - cc[piece]
        if miss > 0: h ^= ZOBRIST_GRAVEYARD[piece][miss]
    return h

# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------
def idx_to_cell(row: int, col: int) -> str: return f"{COL_TO_FILE[col]}{row + 1}"
def in_bounds(row: int, col: int) -> bool: return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

_DIAG         = [(-1,-1),(-1,1),(1,-1),(1,1)]
_ORTHO        = [(-1,0),(1,0),(0,-1),(0,1)]
_KNIGHT_JUMPS = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]

def is_white(piece: int) -> bool: return piece in WHITE_PIECES
def is_black(piece: int) -> bool: return piece in BLACK_PIECES
def same_side(p1: int, p2: int) -> bool: return (is_white(p1) and is_white(p2)) or (is_black(p1) and is_black(p2))

# ---------------------------------------------------------------------------
# Move Generation & Promotion
# ---------------------------------------------------------------------------
def get_available_promotions(board: np.ndarray, playing_white: bool) -> list:
    initial_counts = {WHITE_QUEEN: 1, WHITE_BISHOP: 2, WHITE_KNIGHT: 2, BLACK_QUEEN: 1, BLACK_BISHOP: 2, BLACK_KNIGHT: 2}
    current_counts = {p: 0 for p in initial_counts}
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            p = board[r][c]
            if p in current_counts: current_counts[p] += 1
    available = []
    targets = [WHITE_QUEEN, WHITE_BISHOP, WHITE_KNIGHT] if playing_white else [BLACK_QUEEN, BLACK_BISHOP, BLACK_KNIGHT]
    for p in targets:
        for _ in range(initial_counts[p] - current_counts[p]): available.append(p)
    return available

def get_pawn_moves(board, row, col, piece):
    moves = []
    is_w = is_white(piece)
    direction, promotion_rank = (1, 5) if is_w else (-1, 0)
    def add_move(nr, nc):
        if nr == promotion_rank:
            promotions = get_available_promotions(board, is_w)
            if not promotions: return
            for promo_piece in promotions: moves.append((piece, row, col, nr, nc, promo_piece))
        else: moves.append((piece, row, col, nr, nc, None))
    new_row = row + direction
    if in_bounds(new_row, col) and board[new_row][col] == EMPTY: add_move(new_row, col)
    for dc in [-1, 1]:
        new_col = col + dc
        if in_bounds(new_row, new_col):
            target = board[new_row][new_col]
            if target != EMPTY and not same_side(piece, target): add_move(new_row, new_col)
    return moves

def get_knight_moves(board, row, col, piece):
    return [(piece, row, col, row+dr, col+dc, None) for dr, dc in _KNIGHT_JUMPS
            if in_bounds(row+dr, col+dc) and (board[row+dr][col+dc] == EMPTY or not same_side(piece, board[row+dr][col+dc]))]

def get_sliding_moves(board, row, col, piece, directions):
    moves = []
    for dr, dc in directions:
        nr, nc = row+dr, col+dc
        while in_bounds(nr, nc):
            target = board[nr][nc]
            if target == EMPTY: moves.append((piece, row, col, nr, nc, None))
            elif not same_side(piece, target): moves.append((piece, row, col, nr, nc, None)); break
            else: break
            nr += dr; nc += dc
    return moves

MOVE_GENERATORS = {
    WHITE_PAWN: get_pawn_moves, BLACK_PAWN: get_pawn_moves,
    WHITE_KNIGHT: get_knight_moves, BLACK_KNIGHT: get_knight_moves,
    WHITE_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG),
    BLACK_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG),
    WHITE_QUEEN:  lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG + _ORTHO),
    BLACK_QUEEN:  lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG + _ORTHO),
    WHITE_KING: lambda b, r, c, p: [(p, r, c, r+dr, c+dc, None) for dr in [-1,0,1] for dc in [-1,0,1] if (dr != 0 or dc != 0) and in_bounds(r+dr, c+dc) and (b[r+dr][c+dc] == EMPTY or not same_side(p, b[r+dr][c+dc]))],
    BLACK_KING: lambda b, r, c, p: [(p, r, c, r+dr, c+dc, None) for dr in [-1,0,1] for dc in [-1,0,1] if (dr != 0 or dc != 0) and in_bounds(r+dr, c+dc) and (b[r+dr][c+dc] == EMPTY or not same_side(p, b[r+dr][c+dc]))],
}

def _is_attacked(board, kr: int, kc: int, by_white: bool) -> bool:
    for dr, dc in _ORTHO:
        r, c = kr+dr, kc+dc
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if (by_white and p == WHITE_QUEEN) or (not by_white and p == BLACK_QUEEN): return True
                break
            r += dr; c += dc
    for dr, dc in _DIAG:
        r, c = kr+dr, kc+dc
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if (by_white and p in (WHITE_BISHOP, WHITE_QUEEN)) or (not by_white and p in (BLACK_BISHOP, BLACK_QUEEN)): return True
                break
            r += dr; c += dc
    for dr, dc in _KNIGHT_JUMPS:
        r, c = kr+dr, kc+dc
        if in_bounds(r, c):
            p = board[r][c]
            if (by_white and p == WHITE_KNIGHT) or (not by_white and p == BLACK_KNIGHT): return True
    pawn_dr = -1 if by_white else 1
    for dc in [-1, 1]:
        r, c = kr+pawn_dr, kc+dc
        if in_bounds(r, c):
            p = board[r][c]
            if (by_white and p == WHITE_PAWN) or (not by_white and p == BLACK_PAWN): return True
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0: continue
            r, c = kr+dr, kc+dc
            if in_bounds(r, c):
                p = board[r][c]
                if (by_white and p == WHITE_KING) or (not by_white and p == BLACK_KING): return True
    return False

def is_in_check(board: np.ndarray, checking_white: bool) -> bool:
    our_king = WHITE_KING if checking_white else BLACK_KING
    king_pos = next(((r, c) for r in range(6) for c in range(6) if board[r][c] == our_king), None)
    if not king_pos: return False
    return _is_attacked(board, king_pos[0], king_pos[1], not checking_white)

def get_all_moves(board, playing_white):
    pseudo = []
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) == playing_white:
                gen = MOVE_GENERATORS.get(piece)
                if gen: pseudo.extend(gen(board, r, c, piece))
    our_king = WHITE_KING if playing_white else BLACK_KING
    king_pos = next(((r, c) for r in range(6) for c in range(6) if board[r][c] == our_king), None)
    if king_pos is None: return []
    legal = []
    for m in pseudo:
        piece, sr, sc, dr, dc, promo = m
        captured = make_move(board, m)
        kr, kc = (dr, dc) if piece == our_king else king_pos
        if not _is_attacked(board, kr, kc, not playing_white): legal.append(m)
        unmake_move(board, m, captured)
    return legal

def make_move(board: np.ndarray, m: tuple) -> int:
    piece, sr, sc, dr, dc, promo = m
    captured = board[dr][dc]
    board[sr][sc] = EMPTY
    board[dr][dc] = promo if promo else piece
    return captured

def unmake_move(board: np.ndarray, m: tuple, captured_piece: int):
    piece, sr, sc, dr, dc, promo = m
    board[sr][sc] = piece
    board[dr][dc] = captured_piece

def format_move(p, sr, sc, dr, dc, promo=None):
    return f"{p}:{idx_to_cell(sr,sc)}->{idx_to_cell(dr,dc)}" + (f"={promo}" if promo else "")

# ---------------------------------------------------------------------------
# Evaluation & PSTs
# ---------------------------------------------------------------------------
PST_KNIGHT     = [[-20,-10,-10,-10,-10,-20],[-10,5,10,10,5,-10],[-10,10,20,20,10,-10],[-10,10,20,20,10,-10],[-10,5,10,10,5,-10],[-20,-10,-10,-10,-10,-20]]
PST_BISHOP     = [[-10,-5,-5,-5,-5,-10],[-5,5,10,10,5,-5],[-5,10,15,15,10,-5],[-5,10,15,15,10,-5],[-5,5,10,10,5,-5],[-10,-5,-5,-5,-5,-10]]
PST_PAWN_WHITE = [[0,0,0,0,0,0],[0,0,0,0,0,0],[10,10,15,15,10,10],[20,20,25,25,20,20],[30,30,40,40,30,30],[0,0,0,0,0,0]]
PST_QUEEN      = [[-10,-5,-5,-5,-5,-10],[-5,0,0,0,0,-5],[-5,0,5,5,0,-5],[-5,0,5,5,0,-5],[-5,0,0,0,0,-5],[-10,-5,-5,-5,-5,-10]]
PST_KING_WHITE = [[20,20,10,10,20,20],[0,0,0,0,0,0],[-10,-20,-20,-20,-20,-10],[-20,-30,-40,-40,-30,-20],[-30,-40,-50,-50,-40,-30],[-40,-50,-60,-60,-50,-40]]
PST_PAWN_BLACK = PST_PAWN_WHITE[::-1]
PST_KING_BLACK = PST_KING_WHITE[::-1]

def get_pst_value(p, r, c):
    if p in {WHITE_KNIGHT, BLACK_KNIGHT}: return PST_KNIGHT[r][c]
    if p in {WHITE_BISHOP, BLACK_BISHOP}: return PST_BISHOP[r][c]
    if p in {WHITE_QUEEN,  BLACK_QUEEN}:  return PST_QUEEN[r][c]
    if p == WHITE_PAWN:  return PST_PAWN_WHITE[r][c]
    if p == BLACK_PAWN:  return PST_PAWN_BLACK[r][c]
    if p == WHITE_KING:  return PST_KING_WHITE[r][c]
    if p == BLACK_KING:  return PST_KING_BLACK[r][c]
    return 0

def evaluate(board):
    score = 0.0
    
    # O(n) scan to check if queens are missing (captured into graveyard)
    wq_missing = 1 if WHITE_QUEEN not in board else 0
    bq_missing = 1 if BLACK_QUEEN not in board else 0

    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != EMPTY:
                m_score = PIECE_VALUES.get(p, 0)
                pst = get_pst_value(p, r, c)

                # Advanced Pawn Evaluation (Blockaders & Dynamic Value)
                if p == WHITE_PAWN:
                    passed = True
                    for rr in range(r+1, 6):
                        if board[rr][c] == BLACK_PAWN: passed = False; break
                    if passed:
                        if r < 5 and board[r+1][c] in BLACK_PIECES: m_score -= 40
                        if r == 4 and wq_missing == 1: m_score += 120
                        
                elif p == BLACK_PAWN:
                    passed = True
                    for rr in range(r-1, -1, -1):
                        if board[rr][c] == WHITE_PAWN: passed = False; break
                    if passed:
                        if r > 0 and board[r-1][c] in WHITE_PIECES: m_score += 40
                        if r == 1 and bq_missing == 1: m_score -= 120

                score += (m_score - pst) if is_black(p) else (m_score + pst)
    return score

# ---------------------------------------------------------------------------
# Search Utilities (NMP, SEE, Ordering)
# ---------------------------------------------------------------------------
def _nmp_reduction(depth: int) -> int:
    return NMP_BASE_R if not NMP_ADAPTIVE else (2 if depth <= 4 else 3)

def _nmp_is_safe(board: np.ndarray, playing_white: bool, alpha: float, beta: float) -> bool:
    if is_in_check(board, playing_white): return False
    wm = sum(abs(PIECE_VALUES[board[r][c]]) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE) if board[r][c] in {WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN})
    bm = sum(abs(PIECE_VALUES[board[r][c]]) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE) if board[r][c] in {BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN})
    if wm < NMP_MINOR_THRESHOLD and bm < NMP_MINOR_THRESHOLD: return False
    static = evaluate(board)
    return static >= beta + NMP_MARGIN if playing_white else static <= alpha - NMP_MARGIN

def static_exchange_evaluation(board, sr, sc, dr, dc):
    """
    Fast Ray-Casting SEE. 
    Stands on (dr, dc) and looks outward to count attackers/defenders
    without calling the expensive move generator.
    """
    piece_captured = board[dr][dc]
    if piece_captured == EMPTY: 
        return 0
        
    piece_moved = board[sr][sc]
    is_w = is_white(piece_moved)
    
    enemies = 0
    allies = -1  # Start at -1 to exclude the piece making the initial capture
    
    def tally(p):
        nonlocal enemies, allies
        if is_white(p) == is_w: allies += 1
        else: enemies += 1

    # Orthogonal (Queens)
    for r_dir, c_dir in _ORTHO:
        r, c = dr + r_dir, dc + c_dir
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if p in {WHITE_QUEEN, BLACK_QUEEN}: tally(p)
                break
            r += r_dir; c += c_dir
            
    # Diagonal (Bishops & Queens)
    for r_dir, c_dir in _DIAG:
        r, c = dr + r_dir, dc + c_dir
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if p in {WHITE_BISHOP, BLACK_BISHOP, WHITE_QUEEN, BLACK_QUEEN}: tally(p)
                break
            r += r_dir; c += c_dir

    # Knights
    for r_dir, c_dir in _KNIGHT_JUMPS:
        r, c = dr + r_dir, dc + c_dir
        if in_bounds(r, c):
            p = board[r][c]
            if p in {WHITE_KNIGHT, BLACK_KNIGHT}: tally(p)

    # Pawns (White attacks from dr-1, Black attacks from dr+1)
    for c_dir in [-1, 1]:
        if in_bounds(dr - 1, dc + c_dir):
            p = board[dr - 1][dc + c_dir]
            if p == WHITE_PAWN: tally(p)
        if in_bounds(dr + 1, dc + c_dir):
            p = board[dr + 1][dc + c_dir]
            if p == BLACK_PAWN: tally(p)
            
    # Kings
    for r_dir in [-1, 0, 1]:
        for c_dir in [-1, 0, 1]:
            if r_dir == 0 and c_dir == 0: continue
            r, c = dr + r_dir, dc + c_dir
            if in_bounds(r, c):
                p = board[r][c]
                if p in {WHITE_KING, BLACK_KING}: tally(p)

    # If the opponent has more attackers than you have defenders, it's a losing trade.
    if enemies > allies:
        return -abs(PIECE_VALUES[piece_captured])
        
    return abs(PIECE_VALUES[piece_captured])

def score_move_for_ordering(move, board, ply, tt_move=None):
    p, sr, sc, dr, dc, promo = move
    target = board[dr][dc]
    if tt_move and move == tt_move: return 2_000_000
    if target != EMPTY:
        see_score = static_exchange_evaluation(board, sr, sc, dr, dc)
        if see_score < 0: return 1000 + see_score 
        return 1_000_000 + (10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[p])) + see_score
    if promo: return 950_000
    if move[:5] == KILLER_MOVES[min(ply,63)][0]: return 900_000
    if move[:5] == KILLER_MOVES[min(ply,63)][1]: return 800_000
    return min(HISTORY_TABLE[p][dr][dc], 700_000)

def quiescence(board, alpha, beta, maximizing, start_t, limit):
    global STATS
    if STATS["nodes"] & 255 == 0 and (time.time() - start_t) > limit: raise TimeoutError
    STATS["nodes"] += 1
    stand_pat = evaluate(board)
    if maximizing:
        if stand_pat >= beta:  return beta
        alpha = max(alpha, stand_pat)
    else:
        if stand_pat <= alpha: return alpha
        beta = min(beta, stand_pat)
    
    # Only search captures and promotions; filter losing captures via SEE
    all_moves = get_all_moves(board, maximizing)
    safe_captures = []
    for m in all_moves:
        if board[m[3]][m[4]] == EMPTY and m[5] is None:
            continue
        if m[5] is not None:  # Always search promotions
            safe_captures.append(m)
        elif static_exchange_evaluation(board, m[1], m[2], m[3], m[4]) >= 0:
            safe_captures.append(m)

    safe_captures.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)

    for m in safe_captures:
        captured = make_move(board, m)
        val = quiescence(board, alpha, beta, not maximizing, start_t, limit)
        unmake_move(board, m, captured)
        if maximizing:
            if val > alpha: alpha = val
            if alpha >= beta: return beta
        else:
            if val < beta: beta = val
            if beta <= alpha: return alpha
    return alpha if maximizing else beta

def minimax(board, depth, alpha, beta, maximizing, ply, start_t, limit, null_move_allowed=True):
    global STATS, KILLER_MOVES, HISTORY_TABLE
    b_hash = get_board_hash(board, maximizing)
    if GAME_HISTORY.get(b_hash, 0) >= 2: return 0.0

    orig_alpha, tt_best_move = alpha, None
    for tt in (TRANSPOSITION_TABLE_NEW, TRANSPOSITION_TABLE_OLD):
        if b_hash in tt:
            tt_d, tt_v, tt_f, tt_m = tt[b_hash]
            tt_best_move = tt_m
            if tt_d >= depth:
                adj_v = retrieve_mate_score(tt_v, ply)
                if   tt_f == TT_EXACT: return adj_v
                elif tt_f == TT_LOWER: alpha = max(alpha, adj_v)
                elif tt_f == TT_UPPER: beta  = min(beta,  adj_v)
                if alpha >= beta:      return adj_v
            break

    if depth == 0: return quiescence(board, alpha, beta, maximizing, start_t, limit)

    if STATS["nodes"] & 255 == 0 and (time.time() - start_t) > limit: raise TimeoutError
    STATS["nodes"] += 1

    # [T4] Null Move Pruning
    if null_move_allowed and depth >= NMP_MIN_DEPTH and _nmp_is_safe(board, maximizing, alpha, beta):
        R = _nmp_reduction(depth)
        null_depth = max(0, depth - R - 1)
        null_score = minimax(board, null_depth, alpha, beta, not maximizing, ply+1, start_t, limit, null_move_allowed=False)
        if (maximizing and null_score >= beta) or (not maximizing and null_score <= alpha):
            STATS["nmp_cutoffs"] += 1
            cutoff_val = beta if maximizing else alpha
            TRANSPOSITION_TABLE_NEW[b_hash] = (depth, store_mate_score(cutoff_val, ply), TT_LOWER if maximizing else TT_UPPER, None)
            return cutoff_val

    moves = get_all_moves(board, maximizing)
    if not moves:
        our_king = WHITE_KING if maximizing else BLACK_KING
        kp = next(((r,c) for r in range(6) for c in range(6) if board[r][c] == our_king), None)
        if kp and _is_attacked(board, kp[0], kp[1], not maximizing):
            return -(MATE_VALUE - ply) if maximizing else (MATE_VALUE - ply)
        return 0.0

    moves.sort(key=lambda m: score_move_for_ordering(m, board, ply, tt_best_move), reverse=True)

    best_v = -float('inf') if maximizing else float('inf')
    best_move = moves[0] if moves else None
    in_check_now = is_in_check(board, maximizing)

    for i, m in enumerate(moves):
        captured = make_move(board, m)
        piece, sr, sc, dr, dc, promo = m
        
        # --- T4: PROMOTION THREAT EXTENSION ---
        extension = 1 if (piece == WHITE_PAWN and dr == 4) or (piece == BLACK_PAWN and dr == 1) else 0

        is_capture = (captured != EMPTY)
        is_promo   = (promo is not None)
        is_killer  = (m[:5] == KILLER_MOVES[min(ply, 63)][0] or m[:5] == KILLER_MOVES[min(ply, 63)][1])

        use_lmr = (i >= LMR_MIN_MOVE_INDEX and depth >= LMR_MIN_DEPTH and not is_capture and not is_promo and not in_check_now and not is_killer and extension == 0)

        if use_lmr:
            R = min(max(1, int(math.log(depth) * math.log(i + 1) / 2)), depth - 2)
            STATS["lmr_reductions"] += 1
            
            # Reduced search with null window (bounds depend on node type)
            lmr_alpha, lmr_beta = (alpha, alpha + 1) if maximizing else (beta - 1, beta)
            val = minimax(board, depth - 1 - R + extension, lmr_alpha, lmr_beta, not maximizing, ply + 1, start_t, limit, null_move_allowed=True)
            if (maximizing and val > alpha) or (not maximizing and val < beta):
                STATS["lmr_researches"] += 1
                # Re-search at full depth (add extension)
                val = minimax(board, depth - 1 + extension, alpha, beta, not maximizing, ply + 1, start_t, limit, null_move_allowed=True)
        else:
            # Normal full-depth search (add extension)
            val = minimax(board, depth - 1 + extension, alpha, beta, not maximizing, ply + 1, start_t, limit, null_move_allowed=True)

        unmake_move(board, m, captured)

        if maximizing:
            if val > best_v: best_v = val; best_move = m
            alpha = max(alpha, val)
        else:
            if val < best_v: best_v = val; best_move = m
            beta = min(beta, val)

        if beta <= alpha:
            if board[m[3]][m[4]] == EMPTY:
                clamped_ply = min(ply, 63)
                if m[:5] != KILLER_MOVES[clamped_ply][0]:
                    KILLER_MOVES[clamped_ply][1] = KILLER_MOVES[clamped_ply][0]
                    KILLER_MOVES[clamped_ply][0] = m[:5]
                HISTORY_TABLE[m[0]][m[3]][m[4]] += depth * depth
            STATS["cutoffs"] += 1
            break

    flag = TT_UPPER if best_v <= orig_alpha else TT_LOWER if best_v >= beta else TT_EXACT
    TRANSPOSITION_TABLE_NEW[b_hash] = (depth, store_mate_score(best_v, ply), flag, best_move)
    return best_v

def extract_pv(board: np.ndarray, depth: int, playing_white: bool, root_best_move: tuple = None) -> str:
    pv_moves, current_board, current_white, seen_hashes = [], board.copy(), playing_white, set()
    
    # Force the known actual best move as the first PV move to prevent TT hallucination
    if root_best_move:
        pv_moves.append(format_move(*root_best_move))
        make_move(current_board, root_best_move)
        current_white = not current_white
        depth -= 1

    for _ in range(depth):
        b_hash = get_board_hash(current_board, current_white)
        if b_hash in seen_hashes: break
        seen_hashes.add(b_hash)
        entry = TRANSPOSITION_TABLE_NEW.get(b_hash) or TRANSPOSITION_TABLE_OLD.get(b_hash)
        if not entry: break
        _, _, _, tt_m = entry
        if not tt_m: break
        
        pv_moves.append(format_move(*tt_m))
        make_move(current_board, tt_m) 
        current_white = not current_white
        
    return ", ".join(pv_moves)

def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
    global STATS, HISTORY_TABLE, KILLER_MOVES, TRANSPOSITION_TABLE_NEW, TRANSPOSITION_TABLE_OLD, GAME_HISTORY

    curr_hash = get_board_hash(board, playing_white)
    GAME_HISTORY[curr_hash] = GAME_HISTORY.get(curr_hash, 0) + 1

    if len(TRANSPOSITION_TABLE_NEW) > 1_750_000:
        TRANSPOSITION_TABLE_OLD = TRANSPOSITION_TABLE_NEW.copy()
        TRANSPOSITION_TABLE_NEW.clear()

    # --- T2: VARIANT-AWARE TIME BANKING ---
    current_ply = sum(GAME_HISTORY.values())
    if current_ply <= 8:
        TIME_LIMIT = 2.0  
    elif current_ply <= 30:
        TIME_LIMIT = 2.5  
    else:
        TIME_LIMIT = 1.6  
    # --------------------------------------
    
    start_t = time.time()
    STATS.update({"nodes": 0, "cutoffs": 0, "nmp_cutoffs": 0, "lmr_reductions": 0, "lmr_researches": 0})
    KILLER_MOVES = [[None, None] for _ in range(64)]

    # CRITICAL FIX: Clone the board ONCE per turn. 
    # If TimeoutError destroys the state stack, the real game board remains completely untouched.
    search_board = board.copy()

    legal_moves = get_all_moves(search_board, playing_white)
    if not legal_moves: return None

    if len(legal_moves) == 1:
        STATS["time_spent"] = time.time() - start_t
        STATS["depth_reached"] = 1
        print(f"Forced move played instantly. Time saved: {TIME_LIMIT - STATS['time_spent']:.2f}s")
        return format_move(*legal_moves[0])

    best_m_so_far, best_v_so_far, completed_depth = None, 0.0, 0

    for d in range(1, 64):
        try:
            legal_moves.sort(key=lambda m: score_move_for_ordering(m, search_board, 0), reverse=True)
            t_best_m = None
            t_best_v = -float('inf') if playing_white else float('inf')
            loop_alpha, loop_beta = -float('inf'), float('inf')

            for m in legal_moves:
                if time.time() - start_t > TIME_LIMIT * 0.90: raise TimeoutError
                
                captured = make_move(search_board, m)
                val = minimax(search_board, d - 1, loop_alpha, loop_beta, not playing_white, 1, start_t, TIME_LIMIT * 0.90, null_move_allowed=True)
                unmake_move(search_board, m, captured)
                
                if playing_white:
                    if val > t_best_v: t_best_v, t_best_m = val, m
                    loop_alpha = max(loop_alpha, val)
                else:
                    if val < t_best_v: t_best_v, t_best_m = val, m
                    loop_beta = min(loop_beta, val)

            best_m_so_far, best_v_so_far, completed_depth = t_best_m, t_best_v, d

            if best_m_so_far in legal_moves:
                legal_moves.remove(best_m_so_far)
                legal_moves.insert(0, best_m_so_far)

            if abs(best_v_so_far) > 90000: break

        except TimeoutError:
            break

    STATS["time_spent"] = time.time() - start_t
    STATS["eval_score"] = best_v_so_far
    STATS["depth_reached"] = completed_depth
    nps = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0
    pv_str = extract_pv(search_board, completed_depth, playing_white, best_m_so_far)

    lmr_r, lmr_rs = STATS["lmr_reductions"], STATS["lmr_researches"]
    lmr_acc = f"{lmr_rs/lmr_r:.1%}" if lmr_r > 0 else "n/a"

    print(
        f"Depth: {completed_depth} | Eval: {best_v_so_far:.1f} | "
        f"Nodes: {STATS['nodes']} | Cutoffs: {STATS['cutoffs']} | "
        f"NMP cuts: {STATS['nmp_cutoffs']} | "
        f"LMR: {lmr_r} red / {lmr_rs} re-srch | "
        f"NPS: {nps} | PV: {pv_str}"
    )

    STATS["nps"] = nps
    STATS["pv"]  = pv_str
    HISTORY_TABLE //= 2

    return format_move(*best_m_so_far) if best_m_so_far else None

if __name__ == "__main__":
    initial_board = np.array([
        [ 2,  3,  4,  5,  3,  2],
        [ 1,  1,  1,  1,  1,  1],
        [ 0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0],
        [ 6,  6,  6,  6,  6,  6],
        [ 7,  8,  9, 10,  8,  7],
    ], dtype=int)
    print("Board:\n", initial_board)
    print("Best move:", get_best_move(initial_board, playing_white=True))