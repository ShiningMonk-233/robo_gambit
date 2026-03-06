"""
RoboGambit 2025-26 — Task 1: Autonomous Game Engine
Organised by Aries and Robotics Club, IIT Delhi

Board: 6x6 NumPy array
  - 0  : Empty cell
  - 1  : White Pawn
  - 2  : White Knight
  - 3  : White Bishop
  - 4  : White Queen
  - 5  : White King
  - 6  : Black Pawn
  - 7  : Black Knight
  - 8  : Black Bishop
  - 9  : Black Queen
  - 10 : Black King

Board coordinates:
  - Bottom-left  = A1  (index [0][0])
  - Columns   = A–F (left to right)
  - Rows      = 6-1 (top to bottom)(from white's perspective)

════════════════════════════════════════════════════════
  INTEGRATION: T1 (make/unmake in-place) + T3 (Null Move Pruning)
  
  T1 features preserved:
    + Zobrist graveyard hashing for promoted pieces
    + make_move / unmake_move in-place mutation (no board.copy())
    + Mate score normalization (store_mate_score / retrieve_mate_score)
    + TT best-move ordering at root and in minimax
    + Forced-move instant return optimisation
    + PV extraction via extract_pv()
    + reset_game() helper

  T3 features added:
    + _nmp_reduction()         adaptive R based on depth
    + _nmp_is_safe()           3-gate safety check
    + null_move_allowed param  in minimax signature
    + NMP pruning block        before move generation in minimax
    + STATS["nmp_cutoffs"]     telemetry counter
    + NMP_* constants          (5 tunable values)

  TUNING ROADMAP (update constants as teammates merge their tasks):
    After T6 (better make/unmake): NMP_MIN_DEPTH=3, NMP_ADAPTIVE=True
    After T7 (better eval):        NMP_MARGIN=80
    After T1 (SEE ordering):       NMP_MARGIN=60
════════════════════════════════════════════════════════
"""

import numpy as np
import time
import random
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
    "nmp_cutoffs": 0,   # [T3] branches pruned by null move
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
# [T3] NMP Constants  (tune per roadmap above)
# ---------------------------------------------------------------------------
NMP_MIN_DEPTH       = 4      # → 3 after T6
NMP_BASE_R          = 2
NMP_ADAPTIVE        = False  # → True after T6
NMP_MARGIN          = 150    # cp → 80 after T7, → 60 after T1-SEE
NMP_MINOR_THRESHOLD = 320    # one minor piece worth of material per side

# ---------------------------------------------------------------------------
# Zobrist Hashing & Transposition Table
# ---------------------------------------------------------------------------
random.seed(42)
ZOBRIST_TABLE = [[[random.getrandbits(64) for _ in range(6)] for _ in range(6)] for _ in range(11)]
ZOBRIST_BLACK_TO_MOVE = random.getrandbits(64)

# Graveyard hashes: XOR'd when a promotable piece is missing from the board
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

# Game-level position history for repetition detection (hash → visit count)
GAME_HISTORY = {}


def reset_game():
    """Call at the start of every new game to clear cross-game state."""
    global GAME_HISTORY, KILLER_MOVES, HISTORY_TABLE
    GAME_HISTORY.clear()
    KILLER_MOVES[:] = [[None, None] for _ in range(64)]
    HISTORY_TABLE[:] = 0


def store_mate_score(score: float, ply: int) -> float:
    """Adjust mate scores relative to the root before storing in TT."""
    if score >  90000: return score + ply
    if score < -90000: return score - ply
    return score


def retrieve_mate_score(score: float, ply: int) -> float:
    """Adjust mate scores retrieved from TT to be relative to the current node."""
    if score >  90000: return score - ply
    if score < -90000: return score + ply
    return score


def get_board_hash(board: np.ndarray, playing_white: bool) -> int:
    """
    Zobrist hash that also accounts for pieces sitting in the graveyard
    (promoted pieces that have been captured back off the board).
    """
    h = 0
    current_counts = {
        WHITE_QUEEN: 0, WHITE_BISHOP: 0, WHITE_KNIGHT: 0,
        BLACK_QUEEN: 0, BLACK_BISHOP: 0, BLACK_KNIGHT: 0,
    }
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != EMPTY:
                h ^= ZOBRIST_TABLE[p][r][c]
                if p in current_counts:
                    current_counts[p] += 1

    if not playing_white:
        h ^= ZOBRIST_BLACK_TO_MOVE

    initial_counts = {
        WHITE_QUEEN: 1, WHITE_BISHOP: 2, WHITE_KNIGHT: 2,
        BLACK_QUEEN: 1, BLACK_BISHOP: 2, BLACK_KNIGHT: 2,
    }
    for piece, init_count in initial_counts.items():
        missing = init_count - current_counts[piece]
        if missing > 0:
            h ^= ZOBRIST_GRAVEYARD[piece][missing]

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
            if not promotions:
                return  # no graveyard pieces → pawn is blocked from promoting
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
    moves = []
    for dr, dc in _KNIGHT_JUMPS:
        nr, nc = row + dr, col + dc
        if in_bounds(nr, nc) and (board[nr][nc] == EMPTY or
                                   not same_side(piece, board[nr][nc])):
            moves.append((piece, row, col, nr, nc, None))
    return moves


def get_sliding_moves(board, row, col, piece, directions):
    moves = []
    for dr, dc in directions:
        nr, nc = row + dr, col + dc
        while in_bounds(nr, nc):
            target = board[nr][nc]
            if target == EMPTY:
                moves.append((piece, row, col, nr, nc, None))
            elif not same_side(piece, target):
                moves.append((piece, row, col, nr, nc, None))
                break
            else:
                break
            nr += dr; nc += dc
    return moves


MOVE_GENERATORS = {
    WHITE_PAWN:   get_pawn_moves,
    BLACK_PAWN:   get_pawn_moves,
    WHITE_KNIGHT: get_knight_moves,
    BLACK_KNIGHT: get_knight_moves,
    WHITE_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG),
    BLACK_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG),
    WHITE_QUEEN:  lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG + _ORTHO),
    BLACK_QUEEN:  lambda b, r, c, p: get_sliding_moves(b, r, c, p, _DIAG + _ORTHO),
    WHITE_KING: lambda b, r, c, p: [
        (p, r, c, r+dr, c+dc, None)
        for dr in [-1, 0, 1] for dc in [-1, 0, 1]
        if (dr != 0 or dc != 0) and in_bounds(r+dr, c+dc)
        and (b[r+dr][c+dc] == EMPTY or not same_side(p, b[r+dr][c+dc]))
    ],
    BLACK_KING: lambda b, r, c, p: [
        (p, r, c, r+dr, c+dc, None)
        for dr in [-1, 0, 1] for dc in [-1, 0, 1]
        if (dr != 0 or dc != 0) and in_bounds(r+dr, c+dc)
        and (b[r+dr][c+dc] == EMPTY or not same_side(p, b[r+dr][c+dc]))
    ],
}


def _is_attacked(board, kr: int, kc: int, by_white: bool) -> bool:
    """
    Returns True if square (kr, kc) is attacked by any piece of colour by_white.
    Shoots rays and jumps outward — much faster than generating all opponent moves.
    """
    # Queen/rook orthogonal rays (no rooks in RoboGambit, only queens)
    for dr, dc in _ORTHO:
        r, c = kr+dr, kc+dc
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if (by_white and p == WHITE_QUEEN) or (not by_white and p == BLACK_QUEEN):
                    return True
                break
            r += dr; c += dc

    # Queen/bishop diagonal rays
    for dr, dc in _DIAG:
        r, c = kr+dr, kc+dc
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if (by_white and p in (WHITE_BISHOP, WHITE_QUEEN)) or \
                   (not by_white and p in (BLACK_BISHOP, BLACK_QUEEN)):
                    return True
                break
            r += dr; c += dc

    # Knight
    for dr, dc in _KNIGHT_JUMPS:
        r, c = kr+dr, kc+dc
        if in_bounds(r, c):
            p = board[r][c]
            if (by_white and p == WHITE_KNIGHT) or (not by_white and p == BLACK_KNIGHT):
                return True

    # Pawn — look in the OPPOSITE direction from the king
    pawn_dr = -1 if by_white else 1
    for dc in [-1, 1]:
        r, c = kr+pawn_dr, kc+dc
        if in_bounds(r, c):
            p = board[r][c]
            if (by_white and p == WHITE_PAWN) or (not by_white and p == BLACK_PAWN):
                return True

    # King (adjacent squares)
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0: continue
            r, c = kr+dr, kc+dc
            if in_bounds(r, c):
                p = board[r][c]
                if (by_white and p == WHITE_KING) or (not by_white and p == BLACK_KING):
                    return True

    return False


def is_in_check(board: np.ndarray, checking_white: bool) -> bool:
    """Returns True if the specified side's King is under attack."""
    our_king = WHITE_KING if checking_white else BLACK_KING
    king_pos = next(((r, c) for r in range(6) for c in range(6)
                     if board[r][c] == our_king), None)
    if not king_pos:
        return False
    return _is_attacked(board, king_pos[0], king_pos[1], not checking_white)


def get_all_moves(board, playing_white):
    """Generate all legal moves for the side to move using make/unmake."""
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

    # King was already captured (can occur in deep QSearch nodes)
    if king_pos is None:
        return []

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
    """Modify board in-place; returns the captured piece (0 = empty) for unmake."""
    piece, sr, sc, dr, dc, promo = m
    captured = board[dr][dc]
    board[sr][sc] = EMPTY
    board[dr][dc] = promo if promo else piece
    return captured


def unmake_move(board: np.ndarray, m: tuple, captured_piece: int):
    """Reverse the in-place modification made by make_move."""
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
# [T3] NMP Helper Functions
# ---------------------------------------------------------------------------
def _nmp_reduction(depth: int) -> int:
    """Adaptive reduction R: larger R at higher depths when NMP_ADAPTIVE=True."""
    if not NMP_ADAPTIVE:
        return NMP_BASE_R
    return 2 if depth <= 4 else 3


def _nmp_is_safe(board: np.ndarray, playing_white: bool,
                 alpha: float, beta: float) -> bool:
    """
    Three-gate safety check before attempting a null move.

    Gate 1 — don't do NMP when in check (null move would be illegal).
    Gate 2 — don't do NMP in near-king-and-pawns-only endings (zugzwang risk).
    Gate 3 — only prune when the static eval already beats beta+margin,
              i.e. the position is already so good that giving a free move away
              still wins. This avoids false cutoffs in balanced positions.
    """
    # Gate 1: must not be in check
    if is_in_check(board, playing_white):
        return False

    # Gate 2: at least one minor piece (or queen) must be on the board per side
    white_minor = sum(
        abs(PIECE_VALUES[board[r][c]])
        for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
        if board[r][c] in {WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN}
    )
    black_minor = sum(
        abs(PIECE_VALUES[board[r][c]])
        for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
        if board[r][c] in {BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN}
    )
    if white_minor < NMP_MINOR_THRESHOLD and black_minor < NMP_MINOR_THRESHOLD:
        return False

    # Gate 3: static eval must exceed beta (white) or fall below alpha (black)
    static = evaluate(board)
    if playing_white:
        return static >= beta + NMP_MARGIN
    else:
        return static <= alpha - NMP_MARGIN

# ---------------------------------------------------------------------------
# Search Logic (Iterative Deepening + α-β + NMP + TT)
# ---------------------------------------------------------------------------
def score_move_for_ordering(move, board, ply, tt_move=None):
    p, sr, sc, dr, dc, promo = move
    target = board[dr][dc]
    if tt_move and move == tt_move:           return 2_000_000
    if target != EMPTY:
        return 1_000_000 + (10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[p]))
    if promo:                                 return 950_000
    if move[:5] == KILLER_MOVES[min(ply, 63)][0]: return 900_000
    if move[:5] == KILLER_MOVES[min(ply, 63)][1]: return 800_000
    return min(HISTORY_TABLE[p][dr][dc], 700_000)


def quiescence(board, alpha, beta, maximizing, start_t, limit):
    """Search only captures/promotions until quiet — eliminates horizon effect."""
    global STATS

    if STATS["nodes"] & 1023 == 0 and (time.time() - start_t) > limit:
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
    captures  = [m for m in all_moves
                 if board[m[3]][m[4]] != EMPTY or m[5] is not None]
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
    """
    Negamax-style alpha-beta with:
      - Transposition table (two-generation, EXACT/LOWER/UPPER flags)
      - Mate score normalisation
      - Repetition detection
      - Null Move Pruning  [T3]
      - Killer / History move ordering
      - Quiescence search at leaf nodes
    """
    global STATS, KILLER_MOVES, HISTORY_TABLE

    b_hash = get_board_hash(board, maximizing)

    # 1. Repetition detection: position seen 2+ times in real game → draw
    if GAME_HISTORY.get(b_hash, 0) >= 2:
        return 0.0

    # 2. TT lookup — NEW table first, then OLD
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
            break  # found in NEW; no need to check OLD

    # 3. Leaf → quiescence
    if depth == 0:
        return quiescence(board, alpha, beta, maximizing, start_t, limit)

    # 4. Time check (every 1024 nodes to keep overhead low)
    if STATS["nodes"] & 1023 == 0 and (time.time() - start_t) > limit:
        raise TimeoutError

    STATS["nodes"] += 1

    # -----------------------------------------------------------------------
    # [T3] Null Move Pruning
    #
    # Idea: if we "pass" (give the opponent a free move) and the search still
    # fails high, our position is so strong that we can prune without searching
    # any real moves.  Crucially we only do this when:
    #   - we are NOT already inside a null move search (no consecutive nulls)
    #   - we are deep enough that the reduced search is meaningful
    #   - _nmp_is_safe() passes all three gates
    # -----------------------------------------------------------------------
    if null_move_allowed and depth >= NMP_MIN_DEPTH and \
            _nmp_is_safe(board, maximizing, alpha, beta):

        R          = _nmp_reduction(depth)
        null_depth = max(0, depth - R - 1)

        # Pass: same board, side flipped, no further null moves allowed
        null_score = minimax(
            board, null_depth,
            alpha, beta,
            not maximizing,
            ply + 1, start_t, limit,
            null_move_allowed=False,
        )

        # Fail-high: even giving a free move doesn't hurt → prune
        if (maximizing     and null_score >= beta) or \
           (not maximizing and null_score <= alpha):
            STATS["nmp_cutoffs"] += 1
            cutoff_val = beta if maximizing else alpha
            # Cache the lower/upper bound so siblings can reuse it
            TRANSPOSITION_TABLE_NEW[b_hash] = (
                depth, store_mate_score(cutoff_val, ply),
                TT_LOWER if maximizing else TT_UPPER,
                None,
            )
            return cutoff_val
    # -----------------------------------------------------------------------
    # END [T3] NMP
    # -----------------------------------------------------------------------

    # 5. Generate and order legal moves
    moves = get_all_moves(board, maximizing)
    if not moves:
        our_king = WHITE_KING if maximizing else BLACK_KING
        king_pos = next(((r, c) for r in range(6) for c in range(6)
                         if board[r][c] == our_king), None)
        if king_pos and _is_attacked(board, king_pos[0], king_pos[1], not maximizing):
            return -(MATE_VALUE - ply) if maximizing else (MATE_VALUE - ply)
        return 0.0  # stalemate

    moves.sort(key=lambda m: score_move_for_ordering(m, board, ply, tt_best_move),
               reverse=True)

    best_v    = -float('inf') if maximizing else float('inf')
    best_move = moves[0]

    for m in moves:
        captured = make_move(board, m)
        val = minimax(board, depth - 1, alpha, beta,
                      not maximizing, ply + 1, start_t, limit,
                      null_move_allowed=True)   # reset for each real child
        unmake_move(board, m, captured)

        if maximizing:
            if val > best_v: best_v = val; best_move = m
            alpha = max(alpha, val)
        else:
            if val < best_v: best_v = val; best_move = m
            beta = min(beta, val)

        if beta <= alpha:
            # Update killer / history tables for quiet cut moves
            if board[m[3]][m[4]] == EMPTY:
                if m[:5] != KILLER_MOVES[ply][0]:
                    KILLER_MOVES[ply][1] = KILLER_MOVES[ply][0]
                    KILLER_MOVES[ply][0] = m[:5]
                HISTORY_TABLE[m[0]][m[3]][m[4]] += depth * depth
            STATS["cutoffs"] += 1
            break

    # 6. Store result in TT with correct bound flag
    if   best_v <= orig_alpha: flag = TT_UPPER
    elif best_v >= beta:       flag = TT_LOWER
    else:                      flag = TT_EXACT

    TRANSPOSITION_TABLE_NEW[b_hash] = (depth, store_mate_score(best_v, ply), flag, best_move)
    return best_v


def extract_pv(board: np.ndarray, depth: int, playing_white: bool) -> str:
    """Follow the Transposition Table to build the Principal Variation string."""
    pv_moves     = []
    current_board = board.copy()
    current_white = playing_white
    seen_hashes   = set()

    for _ in range(depth):
        b_hash = get_board_hash(current_board, current_white)
        if b_hash in seen_hashes:
            break
        seen_hashes.add(b_hash)

        entry = TRANSPOSITION_TABLE_NEW.get(b_hash) or TRANSPOSITION_TABLE_OLD.get(b_hash)
        if not entry:
            break

        _, _, _, tt_m = entry
        if not tt_m:
            break

        pv_moves.append(format_move(*tt_m))
        make_move(current_board, tt_m)
        current_white = not current_white

    return ", ".join(pv_moves)


def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
    global STATS, HISTORY_TABLE, KILLER_MOVES
    global TRANSPOSITION_TABLE_NEW, TRANSPOSITION_TABLE_OLD, GAME_HISTORY

    # Record position for repetition detection
    curr_hash = get_board_hash(board, playing_white)
    GAME_HISTORY[curr_hash] = GAME_HISTORY.get(curr_hash, 0) + 1

    # Two-generation TT eviction
    if len(TRANSPOSITION_TABLE_NEW) > 1_750_000:
        TRANSPOSITION_TABLE_OLD = TRANSPOSITION_TABLE_NEW.copy()
        TRANSPOSITION_TABLE_NEW.clear()

    TIME_LIMIT = 2.0
    start_t    = time.time()

    STATS.update({"nodes": 0, "cutoffs": 0, "nmp_cutoffs": 0})
    KILLER_MOVES = [[None, None] for _ in range(64)]

    best_m_so_far, best_v_so_far, completed_depth = None, 0.0, 0

    legal_moves = get_all_moves(board, playing_white)
    if not legal_moves:
        return None

    # Instant-return optimisation: only one legal move → play it immediately
    if len(legal_moves) == 1:
        STATS["time_spent"] = time.time() - start_t
        STATS["depth_reached"] = 1
        print(f"Forced move played instantly. "
              f"Time saved: {TIME_LIMIT - STATS['time_spent']:.2f}s")
        return format_move(*legal_moves[0])

    # Iterative Deepening
    for d in range(1, 15):
        try:
            legal_moves.sort(
                key=lambda m: score_move_for_ordering(m, board, 0), reverse=True
            )
            t_best_m = None
            t_best_v = -float('inf') if playing_white else float('inf')
            alpha, beta = -float('inf'), float('inf')

            for m in legal_moves:
                if time.time() - start_t > TIME_LIMIT * 0.9:
                    raise TimeoutError

                captured = make_move(board, m)
                val = minimax(board, d - 1, alpha, beta,
                              not playing_white, 1, start_t, TIME_LIMIT * 0.95,
                              null_move_allowed=True)
                unmake_move(board, m, captured)

                if playing_white:
                    if val > t_best_v: t_best_v, t_best_m = val, m
                    alpha = max(alpha, val)
                else:
                    if val < t_best_v: t_best_v, t_best_m = val, m
                    beta = min(beta, val)

            best_m_so_far, best_v_so_far, completed_depth = t_best_m, t_best_v, d

            # Promote best move to front for next depth
            if best_m_so_far in legal_moves:
                legal_moves.remove(best_m_so_far)
                legal_moves.insert(0, best_m_so_far)

            # Early exit if mate is found
            if abs(best_v_so_far) > 90000:
                break

        except TimeoutError:
            break

    # Telemetry
    STATS["time_spent"]    = time.time() - start_t
    STATS["eval_score"]    = best_v_so_far
    STATS["depth_reached"] = completed_depth
    nps    = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0
    pv_str = extract_pv(board, completed_depth, playing_white)

    print(
        f"Depth: {completed_depth} | Eval: {best_v_so_far:.1f} | "
        f"Nodes: {STATS['nodes']} | Cutoffs: {STATS['cutoffs']} | "
        f"NMP cuts: {STATS['nmp_cutoffs']} | "
        f"NPS: {nps} | Time: {STATS['time_spent']:.2f}s"
    )

    STATS["nps"] = nps
    STATS["pv"]  = pv_str

    # Age history table to prevent overflow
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