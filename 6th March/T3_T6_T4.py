"""
RoboGambit 2025-26 — Task 1: Autonomous Game Engine
Organised by Aries and Robotics Club, IIT Delhi

════════════════════════════════════════════════════════
  INTEGRATION: T1 (make/unmake) + T3 (NMP) + LMR (Late Move Reductions)

  NOTE: AW (Aspiration Windows) was tested and removed.
    On this 6x6 variant, AW's retry-loop overhead costs a full depth level
    on volatile endgame positions (-70 elo vs baseline). LMR alone is the
    correct next layer — it gains depth without adding retry overhead.

  T1 features:
    + make_move / unmake_move in-place (no board.copy())
    + Zobrist graveyard hashing for promoted pieces
    + Mate score normalisation (store/retrieve_mate_score)
    + TT best-move ordering in minimax and at root
    + Forced-move instant return
    + PV extraction via extract_pv()
    + reset_game() helper

  T3 features:
    + _nmp_reduction() / _nmp_is_safe()
    + null_move_allowed param in minimax
    + NMP pruning block before move generation
    + STATS["nmp_cutoffs"]

  LMR features:
    + LMR_MIN_MOVE_INDEX = 4   first move index eligible for reduction
    + LMR_MIN_DEPTH      = 3   don't reduce at shallow depths
    + log-log R formula        R = max(1, int(log(depth)*log(i+1)/2))
    + zero-window probe        reduced search uses [alpha, alpha+1]
    + re-search on surprise    if reduced val > alpha → full-depth retry
    + skips captures, promos, killers, moves into check
    + STATS["lmr_reductions"]  moves searched at reduced depth
    + STATS["lmr_researches"]  reduced searches that beat alpha (surprises)
    + LMR accuracy ratio       printed as lmr_researches/lmr_reductions

  TUNING ROADMAP:
    After T6 (better make/unmake): NMP_MIN_DEPTH=3, NMP_ADAPTIVE=True
    After T7 (better eval):        NMP_MARGIN=80
    LMR accuracy target:           lmr_researches/lmr_reductions < 15%
    If accuracy > 25%:             raise LMR_MIN_MOVE_INDEX to 5 or 6
════════════════════════════════════════════════════════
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
    "lmr_reductions": 0,   # [LMR] moves searched at reduced depth
    "lmr_researches": 0,   # [LMR] reduced searches that beat alpha (surprises)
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
# [LMR] Late Move Reduction Constants
# ---------------------------------------------------------------------------
LMR_MIN_MOVE_INDEX = 4   # moves 0-3 always get full depth; reduce from index 4+
LMR_MIN_DEPTH      = 3   # don't reduce at depth < 3 (too close to quiescence)

# ---------------------------------------------------------------------------
# [T3] NMP Constants
# ---------------------------------------------------------------------------
NMP_MIN_DEPTH       = 4      # → 3 after T6
NMP_BASE_R          = 2
NMP_ADAPTIVE        = False  # → True after T6
NMP_MARGIN          = 150    # → 80 after T7, → 60 after LMR+SEE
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
def idx_to_cell(row: int, col: int) -> str:
    return f"{COL_TO_FILE[col]}{row + 1}"

def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

_DIAG         = [(-1,-1),(-1,1),(1,-1),(1,1)]
_ORTHO        = [(-1,0),(1,0),(0,-1),(0,1)]
_KNIGHT_JUMPS = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]

def is_white(piece: int) -> bool: return piece in WHITE_PIECES
def is_black(piece: int) -> bool: return piece in BLACK_PIECES
def same_side(p1: int, p2: int) -> bool:
    return (is_white(p1) and is_white(p2)) or (is_black(p1) and is_black(p2))

# ---------------------------------------------------------------------------
# Move Generation & Promotion
# ---------------------------------------------------------------------------
def get_available_promotions(board: np.ndarray, playing_white: bool) -> list:
    initial_counts = {WHITE_QUEEN: 1, WHITE_BISHOP: 2, WHITE_KNIGHT: 2,
                      BLACK_QUEEN: 1, BLACK_BISHOP: 2, BLACK_KNIGHT: 2}
    current_counts = {p: 0 for p in initial_counts}
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            p = board[r][c]
            if p in current_counts: current_counts[p] += 1
    available = []
    targets = [WHITE_QUEEN, WHITE_BISHOP, WHITE_KNIGHT] if playing_white \
              else [BLACK_QUEEN, BLACK_BISHOP, BLACK_KNIGHT]
    for p in targets:
        for _ in range(initial_counts[p] - current_counts[p]):
            available.append(p)
    return available


def get_pawn_moves(board, row, col, piece):
    moves = []
    is_w = is_white(piece)
    direction, promotion_rank = (1, 5) if is_w else (-1, 0)
    def add_move(nr, nc):
        if nr == promotion_rank:
            promotions = get_available_promotions(board, is_w)
            if not promotions: return
            for promo_piece in promotions:
                moves.append((piece, row, col, nr, nc, promo_piece))
        else:
            moves.append((piece, row, col, nr, nc, None))
    new_row = row + direction
    if in_bounds(new_row, col) and board[new_row][col] == EMPTY:
        add_move(new_row, col)
    for dc in [-1, 1]:
        new_col = col + dc
        if in_bounds(new_row, new_col):
            target = board[new_row][new_col]
            if target != EMPTY and not same_side(piece, target):
                add_move(new_row, new_col)
    return moves


def get_knight_moves(board, row, col, piece):
    return [(piece, row, col, row+dr, col+dc, None) for dr, dc in _KNIGHT_JUMPS
            if in_bounds(row+dr, col+dc) and
            (board[row+dr][col+dc] == EMPTY or not same_side(piece, board[row+dr][col+dc]))]


def get_sliding_moves(board, row, col, piece, directions):
    moves = []
    for dr, dc in directions:
        nr, nc = row+dr, col+dc
        while in_bounds(nr, nc):
            target = board[nr][nc]
            if target == EMPTY:
                moves.append((piece, row, col, nr, nc, None))
            elif not same_side(piece, target):
                moves.append((piece, row, col, nr, nc, None)); break
            else:
                break
            nr += dr; nc += dc
    return moves


MOVE_GENERATORS = {
    WHITE_PAWN: get_pawn_moves, BLACK_PAWN: get_pawn_moves,
    WHITE_KNIGHT: get_knight_moves, BLACK_KNIGHT: get_knight_moves,
    WHITE_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG),
    BLACK_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG),
    WHITE_QUEEN:  lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG + _ORTHO),
    BLACK_QUEEN:  lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG + _ORTHO),
    WHITE_KING: lambda b, r, c, p: [
        (p, r, c, r+dr, c+dc, None) for dr in [-1,0,1] for dc in [-1,0,1]
        if (dr != 0 or dc != 0) and in_bounds(r+dr, c+dc)
        and (b[r+dr][c+dc] == EMPTY or not same_side(p, b[r+dr][c+dc]))],
    BLACK_KING: lambda b, r, c, p: [
        (p, r, c, r+dr, c+dc, None) for dr in [-1,0,1] for dc in [-1,0,1]
        if (dr != 0 or dc != 0) and in_bounds(r+dr, c+dc)
        and (b[r+dr][c+dc] == EMPTY or not same_side(p, b[r+dr][c+dc]))],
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
                if (by_white and p in (WHITE_BISHOP, WHITE_QUEEN)) or \
                   (not by_white and p in (BLACK_BISHOP, BLACK_QUEEN)): return True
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
    king_pos = next(((r, c) for r in range(6) for c in range(6)
                     if board[r][c] == our_king), None)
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
    king_pos = next(((r, c) for r in range(6) for c in range(6)
                     if board[r][c] == our_king), None)
    if king_pos is None: return []
    legal = []
    for m in pseudo:
        piece, sr, sc, dr, dc, promo = m
        captured = make_move(board, m)
        kr, kc = (dr, dc) if piece == our_king else king_pos
        if not _is_attacked(board, kr, kc, not playing_white):
            legal.append(m)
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
PST_KNIGHT     = [[-20,-10,-10,-10,-10,-20],[-10,5,10,10,5,-10],[-10,10,20,20,10,-10],
                  [-10,10,20,20,10,-10],[-10,5,10,10,5,-10],[-20,-10,-10,-10,-10,-20]]
PST_BISHOP     = [[-10,-5,-5,-5,-5,-10],[-5,5,10,10,5,-5],[-5,10,15,15,10,-5],
                  [-5,10,15,15,10,-5],[-5,5,10,10,5,-5],[-10,-5,-5,-5,-5,-10]]
PST_PAWN_WHITE = [[0,0,0,0,0,0],[0,0,0,0,0,0],[10,10,15,15,10,10],
                  [20,20,25,25,20,20],[30,30,40,40,30,30],[0,0,0,0,0,0]]
PST_QUEEN      = [[-10,-5,-5,-5,-5,-10],[-5,0,0,0,0,-5],[-5,0,5,5,0,-5],
                  [-5,0,5,5,0,-5],[-5,0,0,0,0,-5],[-10,-5,-5,-5,-5,-10]]
PST_KING_WHITE = [[20,20,10,10,20,20],[0,0,0,0,0,0],[-10,-20,-20,-20,-20,-10],
                  [-20,-30,-40,-40,-30,-20],[-30,-40,-50,-50,-40,-30],[-40,-50,-60,-60,-50,-40]]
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
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != EMPTY:
                m_score = PIECE_VALUES.get(p, 0)
                pst = get_pst_value(p, r, c)
                score += (m_score - pst) if is_black(p) else (m_score + pst)
    return score

# ---------------------------------------------------------------------------
# [T3] NMP Helpers
# ---------------------------------------------------------------------------
def _nmp_reduction(depth: int) -> int:
    return NMP_BASE_R if not NMP_ADAPTIVE else (2 if depth <= 4 else 3)


def _nmp_is_safe(board: np.ndarray, playing_white: bool,
                 alpha: float, beta: float) -> bool:
    if is_in_check(board, playing_white): return False
    wm = sum(abs(PIECE_VALUES[board[r][c]])
             for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
             if board[r][c] in {WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN})
    bm = sum(abs(PIECE_VALUES[board[r][c]])
             for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
             if board[r][c] in {BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN})
    if wm < NMP_MINOR_THRESHOLD and bm < NMP_MINOR_THRESHOLD: return False
    static = evaluate(board)
    return static >= beta + NMP_MARGIN if playing_white else static <= alpha - NMP_MARGIN

# ---------------------------------------------------------------------------
# Search Logic
# ---------------------------------------------------------------------------
def score_move_for_ordering(move, board, ply, tt_move=None):
    p, sr, sc, dr, dc, promo = move
    target = board[dr][dc]
    if tt_move and move == tt_move:               return 2_000_000
    if target != EMPTY:
        return 1_000_000 + (10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[p]))
    if promo:                                     return 950_000
    if move[:5] == KILLER_MOVES[min(ply,63)][0]: return 900_000
    if move[:5] == KILLER_MOVES[min(ply,63)][1]: return 800_000
    return min(HISTORY_TABLE[p][dr][dc], 700_000)


def quiescence(board, alpha, beta, maximizing, start_t, limit):
    global STATS
    # [AW] tightened time check: every 256 nodes instead of 1024
    if STATS["nodes"] & 255 == 0 and (time.time() - start_t) > limit:
        raise TimeoutError
    STATS["nodes"] += 1
    stand_pat = evaluate(board)
    if maximizing:
        if stand_pat >= beta:  return beta
        alpha = max(alpha, stand_pat)
    else:
        if stand_pat <= alpha: return alpha
        beta = min(beta, stand_pat)
    all_moves = get_all_moves(board, maximizing)
    captures  = [m for m in all_moves if board[m[3]][m[4]] != EMPTY or m[5] is not None]
    captures.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)
    for m in captures:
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


def minimax(board, depth, alpha, beta, maximizing, ply, start_t, limit,
            null_move_allowed=True):
    global STATS, KILLER_MOVES, HISTORY_TABLE
    b_hash = get_board_hash(board, maximizing)
    if GAME_HISTORY.get(b_hash, 0) >= 2: return 0.0

    orig_alpha   = alpha
    tt_best_move = None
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

    if depth == 0:
        return quiescence(board, alpha, beta, maximizing, start_t, limit)

    # [AW] tightened time check: every 256 nodes
    if STATS["nodes"] & 255 == 0 and (time.time() - start_t) > limit:
        raise TimeoutError
    STATS["nodes"] += 1

    # [T3] Null Move Pruning
    if null_move_allowed and depth >= NMP_MIN_DEPTH and \
            _nmp_is_safe(board, maximizing, alpha, beta):
        R          = _nmp_reduction(depth)
        null_depth = max(0, depth - R - 1)
        null_score = minimax(board, null_depth, alpha, beta,
                             not maximizing, ply+1, start_t, limit,
                             null_move_allowed=False)
        if (maximizing     and null_score >= beta) or \
           (not maximizing and null_score <= alpha):
            STATS["nmp_cutoffs"] += 1
            cutoff_val = beta if maximizing else alpha
            TRANSPOSITION_TABLE_NEW[b_hash] = (
                depth, store_mate_score(cutoff_val, ply),
                TT_LOWER if maximizing else TT_UPPER, None)
            return cutoff_val

    moves = get_all_moves(board, maximizing)
    if not moves:
        our_king = WHITE_KING if maximizing else BLACK_KING
        kp = next(((r,c) for r in range(6) for c in range(6)
                   if board[r][c] == our_king), None)
        if kp and _is_attacked(board, kp[0], kp[1], not maximizing):
            return -(MATE_VALUE - ply) if maximizing else (MATE_VALUE - ply)
        return 0.0

    moves.sort(key=lambda m: score_move_for_ordering(m, board, ply, tt_best_move),
               reverse=True)

    best_v    = -float('inf') if maximizing else float('inf')
    best_move = moves[0]

    # Pre-compute check status once for LMR gate (are WE currently in check?)
    in_check_now = is_in_check(board, maximizing)

    for i, m in enumerate(moves):
        captured = make_move(board, m)

        # ── [LMR] Late Move Reduction ────────────────────────────────────
        # Conditions to SKIP reduction (move must be searched at full depth):
        #   - First LMR_MIN_MOVE_INDEX moves (top candidates)
        #   - Depth too shallow to reduce meaningfully
        #   - Capture or promotion (tactically forcing)
        #   - We are currently in check (must find escape precisely)
        #   - Move is a killer (previously caused a cutoff — treat as important)
        is_capture = (captured != EMPTY)
        is_promo   = (m[5] is not None)
        is_killer  = (m[:5] == KILLER_MOVES[min(ply, 63)][0] or
                      m[:5] == KILLER_MOVES[min(ply, 63)][1])

        use_lmr = (
            i >= LMR_MIN_MOVE_INDEX
            and depth >= LMR_MIN_DEPTH
            and not is_capture
            and not is_promo
            and not in_check_now
            and not is_killer
        )

        if use_lmr:
            # Log-log formula: reduction grows with both depth and move index
            R = max(1, int(math.log(depth) * math.log(i + 1) / 2))
            R = min(R, depth - 2)   # never reduce to depth 0 or below

            STATS["lmr_reductions"] += 1

            # Zero-window probe at reduced depth
            val = minimax(board, depth - 1 - R,
                          alpha, alpha + 1,
                          not maximizing, ply + 1, start_t, limit,
                          null_move_allowed=True)

            # Surprise: reduced search beat alpha → re-search at full depth
            if (maximizing and val > alpha) or (not maximizing and val < beta):
                STATS["lmr_researches"] += 1
                val = minimax(board, depth - 1,
                              alpha, beta,
                              not maximizing, ply + 1, start_t, limit,
                              null_move_allowed=True)
        else:
            # Full-depth search for important moves
            val = minimax(board, depth - 1, alpha, beta,
                          not maximizing, ply + 1, start_t, limit,
                          null_move_allowed=True)
        # ── END [LMR] ────────────────────────────────────────────────────

        unmake_move(board, m, captured)

        if maximizing:
            if val > best_v: best_v = val; best_move = m
            alpha = max(alpha, val)
        else:
            if val < best_v: best_v = val; best_move = m
            beta = min(beta, val)

        if beta <= alpha:
            if board[m[3]][m[4]] == EMPTY:
                if m[:5] != KILLER_MOVES[ply][0]:
                    KILLER_MOVES[ply][1] = KILLER_MOVES[ply][0]
                    KILLER_MOVES[ply][0] = m[:5]
                HISTORY_TABLE[m[0]][m[3]][m[4]] += depth * depth
            STATS["cutoffs"] += 1
            break

    flag = TT_UPPER if best_v <= orig_alpha else TT_LOWER if best_v >= beta else TT_EXACT
    TRANSPOSITION_TABLE_NEW[b_hash] = (depth, store_mate_score(best_v, ply), flag, best_move)
    return best_v


def extract_pv(board: np.ndarray, depth: int, playing_white: bool) -> str:
    pv_moves      = []
    current_board = board.copy()
    current_white = playing_white
    seen_hashes   = set()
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
    global STATS, HISTORY_TABLE, KILLER_MOVES
    global TRANSPOSITION_TABLE_NEW, TRANSPOSITION_TABLE_OLD, GAME_HISTORY

    curr_hash = get_board_hash(board, playing_white)
    GAME_HISTORY[curr_hash] = GAME_HISTORY.get(curr_hash, 0) + 1

    if len(TRANSPOSITION_TABLE_NEW) > 1_750_000:
        TRANSPOSITION_TABLE_OLD = TRANSPOSITION_TABLE_NEW.copy()
        TRANSPOSITION_TABLE_NEW.clear()

    TIME_LIMIT = 2.0
    start_t    = time.time()

    STATS.update({"nodes": 0, "cutoffs": 0, "nmp_cutoffs": 0,
                  "lmr_reductions": 0, "lmr_researches": 0})
    KILLER_MOVES = [[None, None] for _ in range(64)]

    best_m_so_far, best_v_so_far, completed_depth = None, 0.0, 0

    legal_moves = get_all_moves(board, playing_white)
    if not legal_moves: return None

    if len(legal_moves) == 1:
        STATS["time_spent"]    = time.time() - start_t
        STATS["depth_reached"] = 1
        print(f"Forced move played instantly. Time saved: {TIME_LIMIT - STATS['time_spent']:.2f}s")
        return format_move(*legal_moves[0])

    prev_score = 0.0  # used for move ordering stability across depths

    for d in range(1, 15):
        try:
            legal_moves.sort(
                key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)

            t_best_m = None
            t_best_v = -float('inf') if playing_white else float('inf')
            loop_alpha, loop_beta = -float('inf'), float('inf')

            for m in legal_moves:
                if time.time() - start_t > TIME_LIMIT * 0.90:
                    raise TimeoutError
                captured = make_move(board, m)
                val = minimax(board, d - 1, loop_alpha, loop_beta,
                              not playing_white, 1, start_t,
                              TIME_LIMIT * 0.90,
                              null_move_allowed=True)
                unmake_move(board, m, captured)
                if playing_white:
                    if val > t_best_v: t_best_v, t_best_m = val, m
                    loop_alpha = max(loop_alpha, val)
                else:
                    if val < t_best_v: t_best_v, t_best_m = val, m
                    loop_beta = min(loop_beta, val)

            best_m_so_far   = t_best_m
            best_v_so_far   = t_best_v
            completed_depth = d
            prev_score      = t_best_v

            if best_m_so_far in legal_moves:
                legal_moves.remove(best_m_so_far)
                legal_moves.insert(0, best_m_so_far)

            if abs(best_v_so_far) > 90000: break

        except TimeoutError:
            break

    STATS["time_spent"]    = time.time() - start_t
    STATS["eval_score"]    = best_v_so_far
    STATS["depth_reached"] = completed_depth
    nps    = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0
    pv_str = extract_pv(board, completed_depth, playing_white)

    lmr_r   = STATS["lmr_reductions"]
    lmr_rs  = STATS["lmr_researches"]
    lmr_acc = f"{lmr_rs/lmr_r:.1%}" if lmr_r > 0 else "n/a"

    print(
        f"Depth: {completed_depth} | Eval: {best_v_so_far:.1f} | "
        f"Nodes: {STATS['nodes']} | Cutoffs: {STATS['cutoffs']} | "
        f"Cutoff%: {STATS['cutoffs']/max(STATS['nodes'],1):.1%} | "
        f"NMP: {STATS['nmp_cutoffs']} | "
        f"LMR: {lmr_r} reduced / {lmr_rs} re-searched (accuracy: {lmr_acc}) | "
        f"NPS: {nps} | Time: {STATS['time_spent']:.2f}s"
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