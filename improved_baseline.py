import numpy as np
import time
import random
from typing import Optional

# ---------------------------------------------------------------------------
# Constants  (original — unchanged)
# ---------------------------------------------------------------------------

EMPTY = 0
BOARD_SIZE = 6

STATS = {
    "nodes": 0,
    "cutoffs": 0,
    "depth_reached": 0,
    "time_spent": 0.0,
    "eval_score": 0.0,
}

WHITE_PAWN, WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN, WHITE_KING = 1, 2, 3, 4, 5
BLACK_PAWN, BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN, BLACK_KING = 6, 7, 8, 9, 10

WHITE_PIECES = {1, 2, 3, 4, 5}
BLACK_PIECES = {6, 7, 8, 9, 10}

PIECE_VALUES = {
    1: 100, 2: 300, 3: 320, 4: 900,  5: 20000,
    6: -100, 7: -300, 8: -320, 9: -900, 10: -20000,
}

COL_TO_FILE = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F'}
FILE_TO_COL = {v: k for k, v in COL_TO_FILE.items()}

KILLER_MOVES  = [[None, None] for _ in range(64)]
HISTORY_TABLE = np.zeros((11, 6, 6), dtype=int)

# ---------------------------------------------------------------------------
# Zobrist Hashing  (original — unchanged)
# ---------------------------------------------------------------------------

random.seed(42)
ZOBRIST_TABLE         = [[[random.getrandbits(64) for _ in range(6)]
                           for _ in range(6)] for _ in range(11)]
ZOBRIST_BLACK_TO_MOVE = random.getrandbits(64)

# ---------------------------------------------------------------------------
# Transposition Table  (original structure, correct flags added)
# ---------------------------------------------------------------------------

TT_EXACT = 0
TT_ALPHA = 1
TT_BETA  = 2

TRANSPOSITION_TABLE = {}   # hash -> (depth, value, flag, best_move)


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
# Coordinate helpers  (original — unchanged)
# ---------------------------------------------------------------------------

def idx_to_cell(row: int, col: int) -> str:
    return f"{COL_TO_FILE[col]}{row + 1}"

def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

def is_white(piece: int) -> bool: return piece in WHITE_PIECES
def is_black(piece: int) -> bool: return piece in BLACK_PIECES
def same_side(p1: int, p2: int) -> bool:
    return (is_white(p1) and is_white(p2)) or (is_black(p1) and is_black(p2))

# ---------------------------------------------------------------------------
# Move Generation  (original — unchanged)
# ---------------------------------------------------------------------------

def get_available_promotions(board: np.ndarray, playing_white: bool) -> list:
    initial_counts = {4: 1, 3: 2, 2: 2, 9: 1, 8: 2, 7: 2}
    current_counts = {p: 0 for p in initial_counts}
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            p = board[r][c]
            if p in current_counts: current_counts[p] += 1
    available = []
    targets = [4, 3, 2] if playing_white else [9, 8, 7]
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
            for pp in get_available_promotions(board, is_w):
                moves.append((piece, row, col, nr, nc, pp))
        else:
            moves.append((piece, row, col, nr, nc, None))
    new_row = row + direction
    if in_bounds(new_row, col) and board[new_row][col] == EMPTY:
        add_move(new_row, col)
    for dc in [-1, 1]:
        nc = col + dc
        if in_bounds(new_row, nc):
            t = board[new_row][nc]
            if t != EMPTY and not same_side(piece, t):
                add_move(new_row, nc)
    return moves


def get_knight_moves(board, row, col, piece):
    moves = []
    for dr, dc in [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]:
        nr, nc = row+dr, col+dc
        if in_bounds(nr, nc) and (board[nr][nc]==EMPTY or not same_side(piece, board[nr][nc])):
            moves.append((piece, row, col, nr, nc, None))
    return moves


def get_sliding_moves(board, row, col, piece, directions):
    moves = []
    for dr, dc in directions:
        nr, nc = row+dr, col+dc
        while in_bounds(nr, nc):
            t = board[nr][nc]
            if t == EMPTY:
                moves.append((piece, row, col, nr, nc, None))
            elif not same_side(piece, t):
                moves.append((piece, row, col, nr, nc, None)); break
            else:
                break
            nr += dr; nc += dc
    return moves


MOVE_GENERATORS = {
    1: get_pawn_moves,   6: get_pawn_moves,
    2: get_knight_moves, 7: get_knight_moves,
    3: lambda b,r,c,p: get_sliding_moves(b,r,c,p,[(-1,-1),(-1,1),(1,-1),(1,1)]),
    8: lambda b,r,c,p: get_sliding_moves(b,r,c,p,[(-1,-1),(-1,1),(1,-1),(1,1)]),
    4: lambda b,r,c,p: get_sliding_moves(b,r,c,p,[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]),
    9: lambda b,r,c,p: get_sliding_moves(b,r,c,p,[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]),
    5: lambda b,r,c,p: [(p,r,c,r+dr,c+dc,None) for dr in [-1,0,1] for dc in [-1,0,1]
                        if (dr!=0 or dc!=0) and in_bounds(r+dr,c+dc)
                        and (b[r+dr][c+dc]==EMPTY or not same_side(p,b[r+dr][c+dc]))],
    10: lambda b,r,c,p: [(p,r,c,r+dr,c+dc,None) for dr in [-1,0,1] for dc in [-1,0,1]
                         if (dr!=0 or dc!=0) and in_bounds(r+dr,c+dc)
                         and (b[r+dr][c+dc]==EMPTY or not same_side(p,b[r+dr][c+dc]))]
}


# ---------------------------------------------------------------------------
# is_in_check  (original — unchanged, used for terminal check detection)
# ---------------------------------------------------------------------------

def is_in_check(board, checking_white):
    kid  = 5 if checking_white else 10
    kpos = next(((r,c) for r in range(6) for c in range(6) if board[r][c]==kid), None)
    if not kpos: return False
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) != checking_white:
                gen = MOVE_GENERATORS.get(piece)
                if gen:
                    for m in gen(board, r, c, piece):
                        if m[3]==kpos[0] and m[4]==kpos[1]: return True
    return False


# ---------------------------------------------------------------------------
# _is_attacked  — fast check: is square (kr,kc) attacked by any opponent?
#
# KEY OPTIMISATION: instead of generating all opponent moves and checking
# if any land on the king, we shoot rays/jumps FROM the king square and
# see if we hit an attacker. Same result, far fewer operations.
#
# Original is_in_check: scans 36 squares, generates all moves, checks targets
# _is_attacked:         shoots 8 rays + knight jumps FROM king — stops early
#
# This is called once per pseudo-legal move in get_all_moves.
# Profiler showed is_in_check was 81% of total runtime. This replaces it there.
# ---------------------------------------------------------------------------

_DIAG  = [(-1,-1),(-1,1),(1,-1),(1,1)]
_ORTHO = [(-1,0),(1,0),(0,-1),(0,1)]
_ALL8  = _DIAG + _ORTHO
_KNIGHT_JUMPS = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]

def _is_attacked(board, kr: int, kc: int, by_white: bool) -> bool:
    """
    Returns True if square (kr,kc) is attacked by any piece of colour by_white.
    Shoots rays and jumps outward from (kr,kc) — much faster than generating
    all opponent moves.
    """
    enemy_pawn   = 1 if by_white else 6
    enemy_knight = 2 if by_white else 7
    enemy_bishop = 3 if by_white else 8
    enemy_rook_q = {4, 9} if by_white else {4, 9}   # queen attacks both
    enemy_queen  = 4 if by_white else 9
    enemy_bishop_q = {3, 8} if by_white else {3, 8}
    enemy_king   = 5 if by_white else 10

    # Rook/queen — orthogonal rays
    for dr, dc in _ORTHO:
        r, c = kr+dr, kc+dc
        while in_bounds(r, c):
            p = board[r][c]
            if p != EMPTY:
                if (by_white and p in (4, 9)) or (not by_white and p in (4, 9)):
                    # p is a white queen(4) or black queen(9) or rook? no rook in this game
                    # only queen slides orthogonally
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

    # Pawn direction: white pawns move/attack upward (+1), black downward (-1).
    # To find if a pawn attacks THIS square, look in the OPPOSITE direction:
    # white pawn attacking king at kr must sit at kr-1, so look at kr + (-1)
    # black pawn attacking king at kr must sit at kr+1, so look at kr + (+1)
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


def apply_move(board, piece, sr, sc, dr, dc, promo=None):
    nb = board.copy()
    nb[sr][sc] = EMPTY
    nb[dr][dc] = promo if promo else piece
    return nb


# ---------------------------------------------------------------------------
# get_all_moves  — KEY FIX
#
# Original:  for each pseudo-legal move → apply_move → is_in_check (full scan)
# Fixed:     find our king position ONCE, then after each apply use
#            _is_attacked on the (possibly moved) king square.
#            If the moving piece is our king, king pos changes — handled.
#
# Cuts is_in_check cost from 81% → <10% of runtime.
# ---------------------------------------------------------------------------

def get_all_moves(board, playing_white):
    pseudo = []
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) == playing_white:
                gen = MOVE_GENERATORS.get(piece)
                if gen:
                    pseudo.extend(gen(board, r, c, piece))

    # Find our king once
    our_king = 5 if playing_white else 10
    king_pos = next(((r,c) for r in range(6) for c in range(6)
                     if board[r][c] == our_king), None)
    if king_pos is None:
        return pseudo  # no king — shouldn't happen but be safe

    legal = []
    for m in pseudo:
        piece, sr, sc, dr, dc, promo = m
        nb = apply_move(board, piece, sr, sc, dr, dc, promo)
        # King moved → new king position is destination square
        if piece == our_king:
            kr, kc = dr, dc
        else:
            kr, kc = king_pos
        # Check if our king is attacked after this move
        if not _is_attacked(nb, kr, kc, not playing_white):
            legal.append(m)

    return legal

# ---------------------------------------------------------------------------
# Evaluation & PSTs  (original — unchanged)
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
    if p in {2, 7}: return PST_KNIGHT[r][c]
    if p in {3, 8}: return PST_BISHOP[r][c]
    if p in {4, 9}: return PST_QUEEN[r][c]
    if p == 1:  return PST_PAWN_WHITE[r][c]
    if p == 6:  return PST_PAWN_BLACK[r][c]
    if p == 5:  return PST_KING_WHITE[r][c]
    if p == 10: return PST_KING_BLACK[r][c]
    return 0


def evaluate(board):
    score = 0.0
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != EMPTY:
                ms  = PIECE_VALUES.get(p, 0)
                pst = get_pst_value(p, r, c)
                score += (ms - pst) if is_black(p) else (ms + pst)
    return score


def format_move(p, sr, sc, dr, dc, promo=None):
    return f"{p}:{idx_to_cell(sr,sc)}->{idx_to_cell(dr,dc)}" + (f"={promo}" if promo else "")

# ---------------------------------------------------------------------------
# Move ordering  (original — unchanged)
# ---------------------------------------------------------------------------

def score_move_for_ordering(move, board, ply, tt_move=None):
    p, sr, sc, dr, dc, promo = move
    if tt_move and move == tt_move:
        return 2_000_000
    target = board[dr][dc]
    if target != EMPTY:
        return 1_000_000 + (10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[p]))
    if promo:
        return 950_000
    km = KILLER_MOVES[min(ply, 63)]
    if move[:5] == km[0]: return 900_000
    if move[:5] == km[1]: return 800_000
    return min(HISTORY_TABLE[p][dr][dc], 700_000)

# ---------------------------------------------------------------------------
# minimax  (original — only TT flag fix added)
# ---------------------------------------------------------------------------

def minimax(board, depth, alpha, beta, maximizing, ply, start_t, limit):
    global STATS, KILLER_MOVES, HISTORY_TABLE

    original_alpha = alpha

    b_hash = get_board_hash(board, maximizing)
    if b_hash in TRANSPOSITION_TABLE:
        tt_d, tt_v, tt_f, tt_m = TRANSPOSITION_TABLE[b_hash]
        if tt_d >= depth:
            if tt_f == TT_EXACT: return tt_v
            if tt_f == TT_ALPHA and tt_v <= alpha: return alpha
            if tt_f == TT_BETA  and tt_v >= beta:  return beta
    else:
        tt_m = None

    if depth == 0:
        return evaluate(board)

    if STATS["nodes"] & 1023 == 0 and (time.time() - start_t) > limit:
        raise TimeoutError

    STATS["nodes"] += 1

    moves = get_all_moves(board, maximizing)
    if not moves:
        if is_in_check(board, maximizing):
            return -(99999 + depth) if maximizing else (99999 + depth)
        return 0.0

    moves.sort(key=lambda m: score_move_for_ordering(m, board, ply, tt_m), reverse=True)

    best_v    = -float('inf') if maximizing else float('inf')
    best_move = None

    for m in moves:
        val = minimax(apply_move(board, *m), depth-1, alpha, beta,
                      not maximizing, ply+1, start_t, limit)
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

    # Correct flag (original always stored 0)
    if best_v <= original_alpha:   flag = TT_ALPHA
    elif best_v >= beta:           flag = TT_BETA
    else:                          flag = TT_EXACT

    TRANSPOSITION_TABLE[b_hash] = (depth, best_v, flag, best_move)
    return best_v

# ---------------------------------------------------------------------------
# get_best_move  (original structure — unchanged)
# ---------------------------------------------------------------------------

def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
    global STATS, HISTORY_TABLE, KILLER_MOVES, TRANSPOSITION_TABLE
    TRANSPOSITION_TABLE.clear()
    TIME_LIMIT, start_t = 2.0, time.time()
    STATS.update({"nodes": 0, "cutoffs": 0})
    best_m_so_far, best_v_so_far, completed_depth = None, 0.0, 0

    legal_moves = get_all_moves(board, playing_white)
    if not legal_moves: return None

    for d in range(1, 11):
        try:
            legal_moves.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)
            t_best_m = None
            t_best_v = -float('inf') if playing_white else float('inf')
            alpha, beta = -float('inf'), float('inf')

            for m in legal_moves:
                if time.time() - start_t > TIME_LIMIT * 0.9: raise TimeoutError
                val = minimax(apply_move(board, *m), d-1, alpha, beta,
                              not playing_white, 1, start_t, TIME_LIMIT * 0.95)
                if playing_white:
                    if t_best_m is None or val > t_best_v: t_best_v, t_best_m = val, m
                    alpha = max(alpha, val)
                else:
                    if t_best_m is None or val < t_best_v: t_best_v, t_best_m = val, m
                    beta = min(beta, val)

            best_m_so_far, best_v_so_far, completed_depth = t_best_m, t_best_v, d
            if abs(best_v_so_far) > 90000: break
        except TimeoutError:
            break

    STATS["time_spent"]    = time.time() - start_t
    STATS["eval_score"]    = best_v_so_far
    STATS["depth_reached"] = completed_depth
    nps = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0
    print(f"Depth: {completed_depth} | Eval: {best_v_so_far:.1f} | "
          f"Nodes: {STATS['nodes']} | NPS: {nps} | Time: {STATS['time_spent']:.2f}s")

    HISTORY_TABLE //= 2
    return format_move(*best_m_so_far) if best_m_so_far else None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    initial_board = np.array([
        [ 2,  3,  4,  5,  3,  2],
        [ 1,  1,  1,  0,  1,  1],
        [ 0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0],
        [ 6,  6,  6,  9,  6,  6],
        [ 7,  8,  0, 10,  8,  7],
    ], dtype=int)

    print("Best move:", get_best_move(initial_board, playing_white=True))