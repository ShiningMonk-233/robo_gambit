import numpy as np
import time
import random
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMPTY = 0
BOARD_SIZE = 6

# Stats and Heuristics tracking
STATS = {
    "nodes": 0,
    "cutoffs": 0,
    "depth_reached": 0,
    "time_spent": 0.0,
    "eval_score": 0.0
}

# Piece IDs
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

KILLER_MOVES = [[None, None] for _ in range(64)]
HISTORY_TABLE = np.zeros((11, 6, 6), dtype=int)

# ---------------------------------------------------------------------------
# Zobrist Hashing & Transposition Table (New Efficiency Layer)
# ---------------------------------------------------------------------------
# Table[piece_id][row][col]
random.seed(42) 
ZOBRIST_TABLE = [[[random.getrandbits(64) for _ in range(6)] for _ in range(6)] for _ in range(11)]
ZOBRIST_BLACK_TO_MOVE = random.getrandbits(64)
TRANSPOSITION_TABLE = {} # Stores: { hash: (depth, value, flag) }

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
# Coordinate helpers (Original)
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
# Move Generation & Promotion (Original)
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
            for promo_piece in get_available_promotions(board, is_w):
                moves.append((piece, row, col, nr, nc, promo_piece))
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

def is_in_check(board, checking_white):
    king_id = WHITE_KING if checking_white else BLACK_KING
    king_pos = next(((r, c) for r in range(6) for c in range(6) if board[r][c] == king_id), None)
    if not king_pos: return False
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) != checking_white:
                gen = MOVE_GENERATORS.get(piece)
                if gen:
                    for m in gen(board, r, c, piece):
                        if m[3] == king_pos[0] and m[4] == king_pos[1]: return True
    return False

def get_all_moves(board, playing_white):
    pseudo = []
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) == playing_white:
                gen = MOVE_GENERATORS.get(piece)
                if gen: pseudo.extend(gen(board, r, c, piece))
    return [m for m in pseudo if not is_in_check(apply_move(board, *m), playing_white)]

# ---------------------------------------------------------------------------
# Evaluation & PSTs (Original Strictly Maintained)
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
                score += (m_score - pst) if is_black(p) else (m_score + pst)
    return score

def apply_move(board, piece, sr, sc, dr, dc, promo=None):
    nb = board.copy()
    nb[sr][sc] = EMPTY
    nb[dr][dc] = promo if promo else piece
    return nb

def format_move(p, sr, sc, dr, dc, promo=None):
    return f"{p}:{idx_to_cell(sr,sc)}->{idx_to_cell(dr,dc)}" + (f"={promo}" if promo else "")

# ---------------------------------------------------------------------------
# Search Logic (Integrated TT & Zobrist)
# ---------------------------------------------------------------------------

def score_move_for_ordering(move, board, ply):
    p, sr, sc, dr, dc, promo = move
    target = board[dr][dc]
    if target != EMPTY: return 1000000 + (10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[p]))
    if promo: return 950000
    if move[:5] == KILLER_MOVES[min(ply, 63)][0]: return 900000
    if move[:5] == KILLER_MOVES[min(ply, 63)][1]: return 800000
    return min(HISTORY_TABLE[p][dr][dc], 700000)

def minimax(board, depth, alpha, beta, maximizing, ply, start_t, limit):
    global STATS, KILLER_MOVES, HISTORY_TABLE, TRANSPOSITION_TABLE
    
    # 1. TT Lookup
    b_hash = get_board_hash(board, maximizing)
    if b_hash in TRANSPOSITION_TABLE:
        tt_d, tt_v, tt_f = TRANSPOSITION_TABLE[b_hash]
        if tt_d >= depth: return tt_v

    if depth == 0: return evaluate(board)
    
    # Time check every 1024 nodes
    if STATS["nodes"] & 1023 == 0 and (time.time() - start_t) > limit: raise TimeoutError

    STATS["nodes"] += 1
    moves = get_all_moves(board, maximizing)
    if not moves:
        if is_in_check(board, maximizing): return -(99999 + depth) if maximizing else (99999 + depth)
        return 0.0

    moves.sort(key=lambda m: score_move_for_ordering(m, board, ply), reverse=True)

    best_v = -float('inf') if maximizing else float('inf')
    for m in moves:
        val = minimax(apply_move(board, *m), depth - 1, alpha, beta, not maximizing, ply + 1, start_t, limit)
        if maximizing:
            if val > best_v: best_v = val
            alpha = max(alpha, val)
        else:
            if val < best_v: best_v = val
            beta = min(beta, val)
        
        if beta <= alpha:
            if board[m[3]][m[4]] == EMPTY:
                if m[:5] != KILLER_MOVES[ply][0]:
                    KILLER_MOVES[ply][1] = KILLER_MOVES[ply][0]
                    KILLER_MOVES[ply][0] = m[:5]
                HISTORY_TABLE[m[0]][m[3]][m[4]] += depth * depth
            STATS["cutoffs"] += 1; break

    TRANSPOSITION_TABLE[b_hash] = (depth, best_v, 0)
    return best_v

def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
    global STATS, HISTORY_TABLE, KILLER_MOVES, TRANSPOSITION_TABLE
    TIME_LIMIT, start_t = 2.0, time.time()
    STATS.update({"nodes": 0, "cutoffs": 0})
    best_m_so_far, best_v_so_far, completed_depth = None, 0.0, 0
    
    legal_moves = get_all_moves(board, playing_white)
    if not legal_moves: return None

    for d in range(1, 11):
        try:
            legal_moves.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)
            t_best_m, t_best_v = None, (-float('inf') if playing_white else float('inf'))
            alpha, beta = -float('inf'), float('inf')

            for m in legal_moves:
                if time.time() - start_t > TIME_LIMIT * 0.9: raise TimeoutError
                val = minimax(apply_move(board, *m), d - 1, alpha, beta, not playing_white, 1, start_t, TIME_LIMIT * 0.95)
                if playing_white:
                    if val > t_best_v: t_best_v, t_best_m = val, m
                    alpha = max(alpha, val)
                else:
                    if val < t_best_v: t_best_v, t_best_m = val, m
                    beta = min(beta, val)

            best_m_so_far, best_v_so_far, completed_depth = t_best_m, t_best_v, d
            if abs(best_v_so_far) > 90000: break
        except TimeoutError: break

    STATS["time_spent"] = time.time() - start_t
    STATS["eval_score"], STATS["depth_reached"] = best_v_so_far, completed_depth
    nps = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0
    print(f"Depth: {completed_depth} | Eval: {best_v_so_far:.1f} | Nodes: {STATS['nodes']} | NPS: {nps} | Time: {STATS['time_spent']:.2f}s")
    
    HISTORY_TABLE //= 2
    return format_move(*best_m_so_far) if best_m_so_far else None

if __name__ == "__main__":
    initial_board = np.array([
        [ 2,  3,  4,  5,  3,  2], [ 1,  1,  1,  0,  1,  1], [ 0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0], [ 6,  6,  6,  9,  6,  6], [ 7,  8,  0, 10,  8,  7],
    ], dtype=int)
    print("Best move:", get_best_move(initial_board, playing_white=True))