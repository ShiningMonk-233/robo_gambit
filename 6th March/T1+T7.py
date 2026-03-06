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
    "pv": ""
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
# Zobrist Hashing & Transposition Table
# ---------------------------------------------------------------------------
random.seed(42) 
ZOBRIST_TABLE = [[[random.getrandbits(64) for _ in range(6)] for _ in range(6)] for _ in range(11)]
ZOBRIST_BLACK_TO_MOVE = random.getrandbits(64)

TRANSPOSITION_TABLE_NEW = {}
TRANSPOSITION_TABLE_OLD = {}
KILLER_MOVES = [[None, None] for _ in range(64)]
HISTORY_TABLE = np.zeros((11, 6, 6), dtype=int)

# TT entry flags for correct alpha-beta semantics
TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2

# Game-level position history for repetition detection (hash -> visit count)
GAME_HISTORY = {}  # Updated each real turn; reset externally when a new game starts

def get_board_hash(board: np.ndarray, playing_white: bool) -> int:
    h = 0
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != EMPTY:
                h ^= ZOBRIST_TABLE[p][r][c]
    if not playing_white:
        h ^= ZOBRIST_BLACK_TO_MOVE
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
    targets = [WHITE_QUEEN, WHITE_BISHOP, WHITE_KNIGHT] if playing_white else [BLACK_QUEEN, BLACK_BISHOP, BLACK_KNIGHT]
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
                # No pieces in graveyard — pawn cannot promote; block this move
                return
            for promo_piece in promotions:
                moves.append((piece, row, col, nr, nc, promo_piece))
        else:
            moves.append((piece, row, col, nr, nc, None))
            
    new_row = row + direction
    if in_bounds(new_row, col) and board[new_row][col] == EMPTY: add_move(new_row, col)
    for dc in [-1, 1]:
        new_col = col + dc
        if in_bounds(new_row, new_col):
            target = board[new_row][new_col]
            if target != EMPTY and not same_side(piece, target): add_move(new_row, new_col)
    return moves

def get_knight_moves(board, row, col, piece):
    moves = []
    for dr, dc in [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]:
        nr, nc = row + dr, col + dc
        if in_bounds(nr, nc) and (board[nr][nc] == EMPTY or not same_side(piece, board[nr][nc])):
            moves.append((piece, row, col, nr, nc, None))
    return moves

def get_sliding_moves(board, row, col, piece, directions):
    moves = []
    for dr, dc in directions:
        nr, nc = row + dr, col + dc
        while in_bounds(nr, nc):
            target = board[nr][nc]
            if target == EMPTY: moves.append((piece, row, col, nr, nc, None))
            elif not same_side(piece, target):
                moves.append((piece, row, col, nr, nc, None)); break
            else: break
            nr += dr; nc += dc
    return moves

MOVE_GENERATORS = {
    WHITE_PAWN: get_pawn_moves, BLACK_PAWN: get_pawn_moves,
    WHITE_KNIGHT: get_knight_moves, BLACK_KNIGHT: get_knight_moves,
    WHITE_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, [(-1,-1),(-1,1),(1,-1),(1,1)]),
    BLACK_BISHOP: lambda b, r, c, p: get_sliding_moves(b, r, c, p, [(-1,-1),(-1,1),(1,-1),(1,1)]),
    WHITE_QUEEN: lambda b, r, c, p: get_sliding_moves(b, r, c, p, [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]),
    BLACK_QUEEN: lambda b, r, c, p: get_sliding_moves(b, r, c, p, [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]),
    WHITE_KING: lambda b, r, c, p: [(p, r, c, r+dr, c+dc, None) for dr in [-1,0,1] for dc in [-1,0,1] if (dr!=0 or dc!=0) and in_bounds(r+dr, c+dc) and (b[r+dr][c+dc]==EMPTY or not same_side(p, b[r+dr][c+dc]))],
    BLACK_KING: lambda b, r, c, p: [(p, r, c, r+dr, c+dc, None) for dr in [-1,0,1] for dc in [-1,0,1] if (dr!=0 or dc!=0) and in_bounds(r+dr, c+dc) and (b[r+dr][c+dc]==EMPTY or not same_side(p, b[r+dr][c+dc]))]
}

def _is_attacked(board, kr: int, kc: int, by_white: bool) -> bool:
    """
    Returns True if square (kr,kc) is attacked by any piece of colour by_white.
    Shoots rays and jumps outward from (kr,kc) — much faster than generating
    all opponent moves.
    """
    # Rook/queen — orthogonal rays (Note: no Rooks in RoboGambit, only Queens)
    for dr, dc in _ORTHO:
        r, c = kr+dr, kc+dc
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if (by_white and p == 4) or (not by_white and p == 9):
                    return True
                break
            r += dr; c += dc

    # Bishop/queen — diagonal rays
    for dr, dc in _DIAG:
        r, c = kr+dr, kc+dc
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if (by_white and p in (3, 4)) or (not by_white and p in (8, 9)):
                    return True
                break
            r += dr; c += dc

    # Knight
    for dr, dc in _KNIGHT_JUMPS:
        r, c = kr+dr, kc+dc
        if in_bounds(r, c):
            p = board[r][c]
            if (by_white and p == 2) or (not by_white and p == 7):
                return True

    # Pawn direction: white pawns attack upward (+1), black downward (-1).
    # Look in the OPPOSITE direction from the King.
    pawn_dr = -1 if by_white else 1
    for dc in [-1, 1]:
        r, c = kr+pawn_dr, kc+dc
        if in_bounds(r, c):
            p = board[r][c]
            if (by_white and p == 1) or (not by_white and p == 6):
                return True

    # King (adjacent)
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0: continue
            r, c = kr+dr, kc+dc
            if in_bounds(r, c):
                p = board[r][c]
                if (by_white and p == 5) or (not by_white and p == 10):
                    return True

    return False

def is_in_check(board: np.ndarray, checking_white: bool) -> bool:
    """Returns True if the specified side's King is under attack."""
    our_king = WHITE_KING if checking_white else BLACK_KING
    king_pos = next(((r, c) for r in range(6) for c in range(6) if board[r][c] == our_king), None)
    
    if not king_pos:
        return False
        
    return _is_attacked(board, king_pos[0], king_pos[1], not checking_white)

def get_all_moves(board, playing_white):
    pseudo = []
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) == playing_white:
                gen = MOVE_GENERATORS.get(piece)
                if gen: pseudo.extend(gen(board, r, c, piece))

    # Find our king once
    our_king = WHITE_KING if playing_white else BLACK_KING
    king_pos = next(((r,c) for r in range(6) for c in range(6) if board[r][c] == our_king), None)
    
    # If the king was captured in a previous Quiescence Search node, return no moves
    if king_pos is None:
        return [] 

    legal = []
    for m in pseudo:
        piece, sr, sc, dr, dc, promo = m
        nb = apply_move(board, piece, sr, sc, dr, dc, promo)
        # King moved -> new king position is destination square
        if piece == our_king:
            kr, kc = dr, dc
        else:
            kr, kc = king_pos
        # Check if our king is attacked after this move
        if not _is_attacked(nb, kr, kc, not playing_white):
            # SEE: filter losing captures (optional, can be tuned)
            if board[dr][dc] != EMPTY:
                see_score = static_exchange_evaluation(board, sr, sc, dr, dc)
                if see_score < 0:
                    continue  # Skip losing captures
            legal.append(m)
    return legal

def apply_move(board, piece, sr, sc, dr, dc, promo=None):
    nb = board.copy()
    nb[sr][sc] = EMPTY
    nb[dr][dc] = promo if promo else piece
    return nb

def format_move(p, sr, sc, dr, dc, promo=None):
    return f"{p}:{idx_to_cell(sr,sc)}->{idx_to_cell(dr,dc)}" + (f"={promo}" if promo else "")

# ---------------------------------------------------------------------------
# Evaluation & PSTs
# ---------------------------------------------------------------------------
PST_KNIGHT = [[-20,-10,-10,-10,-10,-20], [-10,5,10,10,5,-10], [-10,10,20,20,10,-10], [-10,10,20,20,10,-10], [-10,5,10,10,5,-10], [-20,-10,-10,-10,-10,-20]]
PST_BISHOP = [[-10,-5,-5,-5,-5,-10], [-5,5,10,10,5,-5], [-5,10,15,15,10,-5], [-5,10,15,15,10,-5], [-5,5,10,10,5,-5], [-10,-5,-5,-5,-5,-10]]
PST_PAWN_WHITE = [[0,0,0,0,0,0], [0,0,0,0,0,0], [10,10,15,15,10,10], [20,20,25,25,20,20], [30,30,40,40,30,30], [0,0,0,0,0,0]]
PST_QUEEN = [[-10,-5,-5,-5,-5,-10], [-5,0,0,0,0,-5], [-5,0,5,5,0,-5], [-5,0,5,5,0,-5], [-5,0,0,0,0,-5], [-10,-5,-5,-5,-5,-10]]
PST_KING_WHITE = [[20,20,10,10,20,20], [0,0,0,0,0,0], [-10,-20,-20,-20,-20,-10], [-20,-30,-40,-40,-30,-20], [-30,-40,-50,-50,-40,-30], [-40,-50,-60,-60,-50,-40]]
PST_PAWN_BLACK = PST_PAWN_WHITE[::-1]
PST_KING_BLACK = PST_KING_WHITE[::-1]

def get_pst_value(p, r, c):
    if p in {WHITE_KNIGHT, BLACK_KNIGHT}: return PST_KNIGHT[r][c]
    if p in {WHITE_BISHOP, BLACK_BISHOP}: return PST_BISHOP[r][c]
    if p in {WHITE_QUEEN, BLACK_QUEEN}: return PST_QUEEN[r][c]
    if p == WHITE_PAWN: return PST_PAWN_WHITE[r][c]
    if p == BLACK_PAWN: return PST_PAWN_BLACK[r][c]
    if p == WHITE_KING: return PST_KING_WHITE[r][c]
    if p == BLACK_KING: return PST_KING_BLACK[r][c]
    return 0

def evaluate(board):
    score = 0.0
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != EMPTY:
                m_score = PIECE_VALUES.get(p, 0)
                pst = get_pst_value(p, r, c)
                # Blockader penalty for passed pawns
                if p == WHITE_PAWN:
                    passed = True
                    for rr in range(r+1, 6):
                        if board[rr][c] == BLACK_PAWN:
                            passed = False
                            break
                    if passed:
                        # Blockader penalty
                        if r < 5 and board[r+1][c] in BLACK_PIECES:
                            m_score -= 40
                        # Dynamic pawn value scaling
                        if r == 4:
                            # Check if Queen is in graveyard
                            initial_counts = {WHITE_QUEEN: 1, WHITE_BISHOP: 2, WHITE_KNIGHT: 2}
                            current_counts = {p: 0 for p in initial_counts}
                            for rr2 in range(6):
                                for cc2 in range(6):
                                    pp = board[rr2][cc2]
                                    if pp in current_counts:
                                        current_counts[pp] += 1
                            if current_counts[WHITE_QUEEN] < initial_counts[WHITE_QUEEN]:
                                m_score += 120  # Pawn is more valuable if Queen can be resurrected
                elif p == BLACK_PAWN:
                    passed = True
                    for rr in range(r-1, -1, -1):
                        if board[rr][c] == WHITE_PAWN:
                            passed = False
                            break
                    if passed:
                        if r > 0 and board[r-1][c] in WHITE_PIECES:
                            m_score += 40
                        if r == 1:
                            initial_counts = {BLACK_QUEEN: 1, BLACK_BISHOP: 2, BLACK_KNIGHT: 2}
                            current_counts = {p: 0 for p in initial_counts}
                            for rr2 in range(6):
                                for cc2 in range(6):
                                    pp = board[rr2][cc2]
                                    if pp in current_counts:
                                        current_counts[pp] += 1
                            if current_counts[BLACK_QUEEN] < initial_counts[BLACK_QUEEN]:
                                m_score -= 120
                score += (m_score - pst) if is_black(p) else (m_score + pst)
    return score

# ---------------------------------------------------------------------------
# Search Logic (Iterative Deepening + TT)
# ---------------------------------------------------------------------------
def static_exchange_evaluation(board, sr, sc, dr, dc):
    """
    Returns net material gain/loss for a capture at (dr, dc).
    Only considers direct attackers/defenders, not deep tactics.
    Negative means losing capture.
    """
    piece_captured = board[dr][dc]
    if piece_captured == EMPTY:
        return 0
    attackers = []
    defenders = []
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p == EMPTY:
                continue
            # Attacker
            if is_white(p) != is_white(piece_captured):
                gen = MOVE_GENERATORS.get(p)
                if gen:
                    for m in gen(board, r, c, p):
                        if m[3] == dr and m[4] == dc:
                            attackers.append((PIECE_VALUES[p], r, c, p))
            # Defender
            else:
                gen = MOVE_GENERATORS.get(p)
                if gen:
                    for m in gen(board, r, c, p):
                        if m[3] == dr and m[4] == dc:
                            defenders.append((PIECE_VALUES[p], r, c, p))
    # Sort attackers/defenders by value (least first)
    attackers.sort()
    defenders.sort()
    # Simple: If more defenders than attackers, it's losing
    if len(defenders) > len(attackers):
        return -abs(PIECE_VALUES[piece_captured])
    # Otherwise, net gain
    return abs(PIECE_VALUES[piece_captured])

def score_move_for_ordering(move, board, ply):
    p, sr, sc, dr, dc, promo = move
    target = board[dr][dc]
    # SEE: Penalize losing captures
    if target != EMPTY:
        see_score = static_exchange_evaluation(board, sr, sc, dr, dc)
        if see_score < 0:
            return 1000 + see_score  # Losing capture, low priority
        return 1000000 + (10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[p])) + see_score
    if promo:
        return 950000
    if move[:5] == KILLER_MOVES[min(ply, 63)][0]:
        return 900000
    if move[:5] == KILLER_MOVES[min(ply, 63)][1]:
        return 800000
    return min(HISTORY_TABLE[p][dr][dc], 700000)

def quiescence(board, alpha, beta, maximizing, start_t, limit):
    """Search only captures until a quiet position is reached (eliminates horizon effect)."""
    global STATS

    if STATS["nodes"] & 1023 == 0 and (time.time() - start_t) > limit:
        raise TimeoutError

    STATS["nodes"] += 1
    stand_pat = evaluate(board)

    if maximizing:
        if stand_pat >= beta: return beta
        alpha = max(alpha, stand_pat)
    else:
        if stand_pat <= alpha: return alpha
        beta = min(beta, stand_pat)

    # Only search captures and promotions
    all_moves = get_all_moves(board, maximizing)
    captures = [m for m in all_moves if board[m[3]][m[4]] != EMPTY or m[5] is not None]
    captures.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)

    for m in captures:
        val = quiescence(apply_move(board, *m), alpha, beta, not maximizing, start_t, limit)
        if maximizing:
            if val > alpha: alpha = val
            if alpha >= beta: return beta
        else:
            if val < beta: beta = val
            if beta <= alpha: return alpha

    return alpha if maximizing else beta


def minimax(board, depth, alpha, beta, maximizing, ply, start_t, limit):
    global STATS, KILLER_MOVES, HISTORY_TABLE

    b_hash = get_board_hash(board, maximizing)

    # 1. Repetition detection: position seen 2+ times in actual game → near 3-fold draw
    if GAME_HISTORY.get(b_hash, 0) >= 2:
        return 0.0

    # 2. TT Lookup with correct flag semantics (NEW first, then OLD)
    orig_alpha = alpha
    if b_hash in TRANSPOSITION_TABLE_NEW:
        tt_d, tt_v, tt_f, tt_m = TRANSPOSITION_TABLE_NEW[b_hash]
        if tt_d >= depth:
            if tt_f == TT_EXACT: return tt_v
            elif tt_f == TT_LOWER: alpha = max(alpha, tt_v)
            elif tt_f == TT_UPPER: beta = min(beta, tt_v)
            if alpha >= beta: return tt_v
    elif b_hash in TRANSPOSITION_TABLE_OLD:
        tt_d, tt_v, tt_f, tt_m = TRANSPOSITION_TABLE_OLD[b_hash]
        if tt_d >= depth:
            if tt_f == TT_EXACT: return tt_v
            elif tt_f == TT_LOWER: alpha = max(alpha, tt_v)
            elif tt_f == TT_UPPER: beta = min(beta, tt_v)
            if alpha >= beta: return tt_v

    # 3. At leaf depth, run quiescence instead of raw evaluate
    if depth == 0: return quiescence(board, alpha, beta, maximizing, start_t, limit)

    # Check time limit every 1024 nodes to save CPU cycles
    if STATS["nodes"] & 1023 == 0 and (time.time() - start_t) > limit:
        raise TimeoutError

    STATS["nodes"] += 1
    moves = get_all_moves(board, maximizing)
    if not moves:
        our_king = WHITE_KING if maximizing else BLACK_KING
        king_pos = next(((r,c) for r in range(6) for c in range(6) if board[r][c] == our_king), None)
        if king_pos and _is_attacked(board, king_pos[0], king_pos[1], not maximizing): 
            return -(99999 + depth) if maximizing else (99999 + depth)
        return 0.0

    moves.sort(key=lambda m: score_move_for_ordering(m, board, ply), reverse=True)

    best_v = -float('inf') if maximizing else float('inf')
    best_move = moves[0] if moves else None
    for m in moves:
        val = minimax(apply_move(board, *m), depth - 1, alpha, beta, not maximizing, ply + 1, start_t, limit)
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

    # 4. Store to TT with correct flag
    if best_v <= orig_alpha:       flag = TT_UPPER
    elif best_v >= beta:           flag = TT_LOWER
    else:                          flag = TT_EXACT
    TRANSPOSITION_TABLE_NEW[b_hash] = (depth, best_v, flag, best_move)
    return best_v

def extract_pv(board: np.ndarray, depth: int, playing_white: bool) -> str:
    """Follows the Transposition Table to build the Principal Variation string."""
    pv_moves = []
    current_board = board.copy()
    current_white = playing_white
    seen_hashes = set()
    
    # Trace the line up to the depth we actually searched
    for _ in range(depth):
        b_hash = get_board_hash(current_board, current_white)
        
        # Stop immediately if we hit a position we've already seen in this line (infinite loop protection)
        if b_hash in seen_hashes:
            break
        seen_hashes.add(b_hash)
        
        # Read the TT (Check NEW first, then OLD)
        entry = TRANSPOSITION_TABLE_NEW.get(b_hash) or TRANSPOSITION_TABLE_OLD.get(b_hash)
        
        # If the position isn't in the TT, the line ends here
        if not entry:
            break
            
        tt_d, tt_v, tt_f, tt_m = entry
        
        # If the TT entry doesn't have a best move stored, the line ends here
        if not tt_m:
            break
            
        # Format the move and add it to our list
        pv_moves.append(format_move(*tt_m))
        
        # Apply the move to our temporary board to find the next hash
        current_board = apply_move(current_board, *tt_m)
        current_white = not current_white
        
    return ", ".join(pv_moves)

def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
    global STATS, HISTORY_TABLE, KILLER_MOVES
    global TRANSPOSITION_TABLE_NEW, TRANSPOSITION_TABLE_OLD, GAME_HISTORY

    # Record this board position in game history for repetition detection
    curr_hash = get_board_hash(board, playing_white)
    GAME_HISTORY[curr_hash] = GAME_HISTORY.get(curr_hash, 0) + 1

    if len(TRANSPOSITION_TABLE_NEW) > 1_750_000:
        TRANSPOSITION_TABLE_OLD = TRANSPOSITION_TABLE_NEW.copy()
        TRANSPOSITION_TABLE_NEW.clear()
        
    TIME_LIMIT = 2.0 
    start_t = time.time()
    
    STATS.update({"nodes": 0, "cutoffs": 0})
    KILLER_MOVES = [[None, None] for _ in range(64)]
    
    best_m_so_far, best_v_so_far, completed_depth = None, 0.0, 0
    
    legal_moves = get_all_moves(board, playing_white)
    if not legal_moves: return None

    # Iterative Deepening Loop
    for d in range(1, 15):
        try:
            legal_moves.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)
            t_best_m, t_best_v = None, (-float('inf') if playing_white else float('inf'))
            alpha, beta = -float('inf'), float('inf')

            for m in legal_moves:
                if time.time() - start_t > TIME_LIMIT * 0.9: 
                    raise TimeoutError
                
                val = minimax(apply_move(board, *m), d - 1, alpha, beta, not playing_white, 1, start_t, TIME_LIMIT * 0.95)
                
                if playing_white:
                    if val > t_best_v: t_best_v, t_best_m = val, m
                    alpha = max(alpha, val)
                else:
                    if val < t_best_v: t_best_v, t_best_m = val, m
                    beta = min(beta, val)

            best_m_so_far, best_v_so_far, completed_depth = t_best_m, t_best_v, d
            
            # Put the best move at the front of the list for the next depth
            if best_m_so_far in legal_moves:
                legal_moves.remove(best_m_so_far)
                legal_moves.insert(0, best_m_so_far)
                
            if abs(best_v_so_far) > 90000: break
            
        except TimeoutError: 
            break

    # Telemetry
    STATS["time_spent"] = time.time() - start_t
    STATS["eval_score"], STATS["depth_reached"] = best_v_so_far, completed_depth
    nps = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0
    pv_str = extract_pv(board, completed_depth, playing_white)  # Ensure extract_pv is defined!
    
    terminal_str = f"Depth: {completed_depth} | Eval: {best_v_so_far:.1f} | Nodes: {STATS['nodes']} | Cutoffs: {STATS['cutoffs']} | NPS: {nps} | Time: {STATS['time_spent']:.2f}s"
    print(terminal_str)
    
    STATS["nps"] = nps
    STATS["pv"] = pv_str

    # Age History Table to prevent overflow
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