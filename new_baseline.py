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

Move output format:  "<piece_id>:<source_cell>-><target_cell>"
  e.g.  "1:B3->B4"   (White Pawn moves from B3 to B4)
"""

import numpy as np
import time
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMPTY = 0

STATS = {
    "nodes": 0,
    "cutoffs": 0,
    "depth_reached": 0,
    "time_spent": 0.0,
    "eval_score": 0.0
}

# Piece IDs
WHITE_PAWN   = 1
WHITE_KNIGHT = 2
WHITE_BISHOP = 3
WHITE_QUEEN  = 4
WHITE_KING   = 5
BLACK_PAWN   = 6
BLACK_KNIGHT = 7
BLACK_BISHOP = 8
BLACK_QUEEN  = 9
BLACK_KING   = 10

WHITE_PIECES = {WHITE_PAWN, WHITE_KNIGHT, WHITE_BISHOP, WHITE_QUEEN, WHITE_KING}
BLACK_PIECES = {BLACK_PAWN, BLACK_KNIGHT, BLACK_BISHOP, BLACK_QUEEN, BLACK_KING}

BOARD_SIZE = 6

PIECE_VALUES = {
    WHITE_PAWN:   100,
    WHITE_KNIGHT: 300,
    WHITE_BISHOP: 320,
    WHITE_QUEEN:  900,
    WHITE_KING:  20000,
    BLACK_PAWN:  -100,
    BLACK_KNIGHT:-300,
    BLACK_BISHOP:-320,
    BLACK_QUEEN: -900,
    BLACK_KING: -20000,
}
# Column index → letter
COL_TO_FILE = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F'}
FILE_TO_COL = {v: k for k, v in COL_TO_FILE.items()}

KILLER_MOVES = [[None, None] for _ in range(64)]

HISTORY_TABLE = np.zeros((11, 6, 6), dtype=int)

# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def idx_to_cell(row: int, col: int) -> str:
    """Convert (row, col) zero-indexed to board notation e.g. (0,0) -> 'A1'."""
    return f"{COL_TO_FILE[col]}{row + 1}"

def cell_to_idx(cell: str):
    """Convert board notation e.g. 'A1' -> (row=0, col=0)."""
    col = FILE_TO_COL[cell[0].upper()]
    row = int(cell[1]) - 1
    return row, col

def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

def is_white(piece: int) -> bool:
    return piece in WHITE_PIECES

def is_black(piece: int) -> bool:
    return piece in BLACK_PIECES

def same_side(p1: int, p2: int) -> bool:
    return (is_white(p1) and is_white(p2)) or (is_black(p1) and is_black(p2))

def get_available_promotions(board: np.ndarray, playing_white: bool) -> list:
    """
    Deduces which pieces have been captured and are available for promotion.
    Returns a list of piece IDs.
    """
    # Define the initial piece counts for a 6x6 RoboGambit game
    initial_counts = {
        WHITE_QUEEN: 1, WHITE_BISHOP: 2, WHITE_KNIGHT: 2,
        BLACK_QUEEN: 1, BLACK_BISHOP: 2, BLACK_KNIGHT: 2
    }
    
    # Count current pieces on the board
    current_counts = {
        WHITE_QUEEN: 0, WHITE_BISHOP: 0, WHITE_KNIGHT: 0,
        BLACK_QUEEN: 0, BLACK_BISHOP: 0, BLACK_KNIGHT: 0
    }
    
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            piece = board[r][c]
            if piece in current_counts:
                current_counts[piece] += 1
                
    # Determine the graveyard based on the player's color
    available_promotions = []
    
    if playing_white:
        if current_counts[WHITE_QUEEN] < initial_counts[WHITE_QUEEN]:
            available_promotions.append(WHITE_QUEEN)
        for _ in range(initial_counts[WHITE_BISHOP] - current_counts[WHITE_BISHOP]):
            available_promotions.append(WHITE_BISHOP)
        for _ in range(initial_counts[WHITE_KNIGHT] - current_counts[WHITE_KNIGHT]):
            available_promotions.append(WHITE_KNIGHT)
    else:
        if current_counts[BLACK_QUEEN] < initial_counts[BLACK_QUEEN]:
            available_promotions.append(BLACK_QUEEN)
        for _ in range(initial_counts[BLACK_BISHOP] - current_counts[BLACK_BISHOP]):
            available_promotions.append(BLACK_BISHOP)
        for _ in range(initial_counts[BLACK_KNIGHT] - current_counts[BLACK_KNIGHT]):
            available_promotions.append(BLACK_KNIGHT)
        
    return available_promotions

# ---------------------------------------------------------------------------
# Move generation  
# ---------------------------------------------------------------------------

def get_pawn_moves(board: np.ndarray, row: int, col: int, piece: int):
    moves = []
    is_w = is_white(piece)
    direction = 1 if is_w else -1
    promotion_rank = 5 if is_w else 0

    def add_move(nr, nc):
        if nr == promotion_rank:
            promotions = get_available_promotions(board, is_w)
            for promo_piece in promotions:
                # Add a 6th element to the tuple for the promoted piece
                moves.append((piece, row, col, nr, nc, promo_piece))
        else:
            moves.append((piece, row, col, nr, nc, None))

    # 1. Forward Move
    new_row = row + direction
    if in_bounds(new_row, col) and board[new_row][col] == EMPTY:
        add_move(new_row, col)

    # 2. Diagonal Captures
    for dc in [-1, 1]:
        new_col = col + dc
        if in_bounds(new_row, new_col):
            target = board[new_row][new_col]
            if target != EMPTY and not same_side(piece, target):
                add_move(new_row, new_col)
                
    return moves


def get_knight_moves(board: np.ndarray, row: int, col: int, piece: int):
    moves = []
    knight_jumps = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), 
                    (1, -2), (1, 2), (2, -1), (2, 1)]
    for dr, dc in knight_jumps:
        nr, nc = row + dr, col + dc
        if in_bounds(nr, nc):
            target = board[nr][nc]
            if target == EMPTY or not same_side(piece, target):
                moves.append((piece, row, col, nr, nc, None))
    return moves


def get_sliding_moves(board: np.ndarray, row: int, col: int, piece: int, directions):
    """Generic sliding piece (bishop / queen directions)."""
    moves = []
    for dr, dc in directions:
        nr, nc = row + dr, col + dc
        while in_bounds(nr, nc):
            target = board[nr][nc]
            if target == EMPTY:
                moves.append((piece, row, col, nr, nc, None))
            elif not same_side(piece, target):
                moves.append((piece, row, col, nr, nc, None))
                break # Capture, but cannot slide further
            else:
                break # Blocked by friendly piece
            nr += dr
            nc += dc
    return moves


def get_bishop_moves(board: np.ndarray, row: int, col: int, piece: int):
    diagonals = [(-1,-1),(-1,1),(1,-1),(1,1)]
    return get_sliding_moves(board, row, col, piece, diagonals)


def get_queen_moves(board: np.ndarray, row: int, col: int, piece: int):
    all_dirs = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    return get_sliding_moves(board, row, col, piece, all_dirs)


def get_king_moves(board: np.ndarray, row: int, col: int, piece: int):
    moves = []
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0: continue
            nr, nc = row + dr, col + dc
            if in_bounds(nr, nc):
                target = board[nr][nc]
                if target == EMPTY or not same_side(piece, target):
                    moves.append((piece, row, col, nr, nc, None))
    return moves


MOVE_GENERATORS = {
    WHITE_PAWN:   get_pawn_moves,
    WHITE_KNIGHT: get_knight_moves,
    WHITE_BISHOP: get_bishop_moves,
    WHITE_QUEEN:  get_queen_moves,
    WHITE_KING:   get_king_moves,
    BLACK_PAWN:   get_pawn_moves,
    BLACK_KNIGHT: get_knight_moves,
    BLACK_BISHOP: get_bishop_moves,
    BLACK_QUEEN:  get_queen_moves,
    BLACK_KING:   get_king_moves,
}

def is_in_check(board: np.ndarray, checking_white: bool) -> bool:
    """Returns True if the specified side's King is under attack."""
    king_id = WHITE_KING if checking_white else BLACK_KING
    king_pos = None
    
    # Find the king
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == king_id:
                king_pos = (r, c)
                break
        if king_pos: break
        
    if not king_pos:
        return False # Should theoretically never happen in a valid game

    # Generate pseudo-legal moves for the OPPONENT to see if they can hit the king
    opponent_moves = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) != checking_white:
                generator = MOVE_GENERATORS.get(piece)
                if generator:
                    opponent_moves.extend(generator(board, r, c, piece))
                    
    # Check if any opponent move targets the king's square
    for move in opponent_moves:
        if move[3] == king_pos[0] and move[4] == king_pos[1]:
            return True
            
    return False

def get_all_moves(board: np.ndarray, playing_white: bool):
    """Return list of legal moves, filtering out moves that leave king in check."""
    pseudo_legal_moves = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            piece = board[r][c]
            if piece != EMPTY and is_white(piece) == playing_white:
                generator = MOVE_GENERATORS.get(piece)
                if generator:
                    pseudo_legal_moves.extend(generator(board, r, c, piece))
                    
    legal_moves = []
    for move in pseudo_legal_moves:
        # Simulate the move
        test_board = apply_move(board, move[0], move[1], move[2], move[3], move[4], move[5])
        # Only keep it if it doesn't leave us in check
        if not is_in_check(test_board, playing_white):
            legal_moves.append(move)
            
    return legal_moves

# ---------------------------------------------------------------------------
# Board evaluation heuristic (Piece-Square Tables)
# ---------------------------------------------------------------------------

# 6x6 Piece-Square Tables (from White's perspective)
# Positive numbers encourage the piece to move there.

PST_KNIGHT = [
    [-20, -10, -10, -10, -10, -20],
    [-10,   5,  10,  10,   5, -10],
    [-10,  10,  20,  20,  10, -10],
    [-10,  10,  20,  20,  10, -10],
    [-10,   5,  10,  10,   5, -10],
    [-20, -10, -10, -10, -10, -20]
]

PST_BISHOP = [
    [-10,  -5,  -5,  -5,  -5, -10],
    [ -5,   5,  10,  10,   5,  -5],
    [ -5,  10,  15,  15,  10,  -5],
    [ -5,  10,  15,  15,  10,  -5],
    [ -5,   5,  10,  10,   5,  -5],
    [-10,  -5,  -5,  -5,  -5, -10]
]

# Pawns want to push forward (White starts at row 1, promotes at row 5)
PST_PAWN_WHITE = [
    [  0,   0,   0,   0,   0,   0], # Row 0 (Back rank - impossible)
    [  0,   0,   0,   0,   0,   0], # Row 1 (Starting rank)
    [ 10,  10,  15,  15,  10,  10], # Row 2
    [ 20,  20,  25,  25,  20,  20], # Row 3
    [ 30,  30,  40,  40,  30,  30], # Row 4 (One step from promotion!)
    [  0,   0,   0,   0,   0,   0]  # Row 5 (Promotion happens, so pawn value disappears)
]

PST_QUEEN = [
    [-10,  -5,  -5,  -5,  -5, -10],
    [ -5,   0,   0,   0,   0,  -5],
    [ -5,   0,   5,   5,   0,  -5],
    [ -5,   0,   5,   5,   0,  -5],
    [ -5,   0,   0,   0,   0,  -5],
    [-10,  -5,  -5,  -5,  -5, -10]
]

# King wants to stay tucked away safely on the back rank
PST_KING_WHITE = [
    [ 20,  20,  10,  10,  20,  20], # Row 0 (Back rank)
    [  0,   0,   0,   0,   0,   0], # Row 1
    [-10, -20, -20, -20, -20, -10], # Row 2
    [-20, -30, -40, -40, -30, -20], # Row 3
    [-30, -40, -50, -50, -40, -30], # Row 4
    [-40, -50, -60, -60, -50, -40]  # Row 5
]

# Reverse the asymmetrical tables for Black
PST_PAWN_BLACK = PST_PAWN_WHITE[::-1]
PST_KING_BLACK = PST_KING_WHITE[::-1]

def get_pst_value(piece: int, row: int, col: int) -> int:
    """Returns the positional bonus for a piece at a specific square."""
    if piece == WHITE_KNIGHT or piece == BLACK_KNIGHT:
        return PST_KNIGHT[row][col]
    elif piece == WHITE_BISHOP or piece == BLACK_BISHOP:
        return PST_BISHOP[row][col]
    elif piece == WHITE_QUEEN or piece == BLACK_QUEEN:
        return PST_QUEEN[row][col]
    elif piece == WHITE_PAWN:
        return PST_PAWN_WHITE[row][col]
    elif piece == BLACK_PAWN:
        return PST_PAWN_BLACK[row][col]
    elif piece == WHITE_KING:
        return PST_KING_WHITE[row][col]
    elif piece == BLACK_KING:
        return PST_KING_BLACK[row][col]
    return 0

def evaluate(board: np.ndarray) -> float:
    """
    Static board evaluation from White's perspective.
    Combines raw material value with Piece-Square Table (PST) positional bonuses.
    """
    score = 0.0
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            piece = board[row][col]
            if piece != EMPTY:
                # 1. Base Material Score (White is +, Black is -)
                material_score = PIECE_VALUES.get(piece, 0)
                
                # 2. Positional PST Score
                pst_bonus = get_pst_value(piece, row, col)
                
                # If Black, the bonus must make the overall score MORE negative
                if is_black(piece):
                    score += (material_score - pst_bonus)
                else:
                    score += (material_score + pst_bonus)
                    
    return score

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def apply_move(board: np.ndarray, piece, src_row, src_col, dst_row, dst_col, promo_piece=None) -> np.ndarray:
    new_board = board.copy()
    new_board[src_row][src_col] = EMPTY
    # If it's a promotion, place the new piece. Otherwise, move the original piece.
    new_board[dst_row][dst_col] = promo_piece if promo_piece is not None else piece
    return new_board



# ---------------------------------------------------------------------------
# Format move string
# ---------------------------------------------------------------------------

def format_move(piece: int, src_row: int, src_col: int, dst_row: int, dst_col: int, promo_piece=None) -> str:
    src_cell = idx_to_cell(src_row, src_col)
    dst_cell = idx_to_cell(dst_row, dst_col)
    
    # Base string according to rulebook
    move_str = f"{piece}:{src_cell}->{dst_cell}"

    if promo_piece is not None:
        move_str += f"={promo_piece}"

    return move_str

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

#============================ Move ordering heuristic for minimax ============================
def score_move_for_ordering(move: tuple, board: np.ndarray, ply: int) -> int:
    piece, src_r, src_c, dst_r, dst_c, promo_piece = move
    target_piece = board[dst_r][dst_c]

    # 1. Captures (MVV-LVA)
    if target_piece != EMPTY:
        return 1000000 + (10 * abs(PIECE_VALUES[target_piece]) - abs(PIECE_VALUES[piece]))

    # 2. PROMOTIONS (The missing piece)
    # If a pawn is promoting, it's a massive tactical change.
    if promo_piece is not None:
        return 950000

    # Depth (Ply) safety
    killer_depth = min(ply, len(KILLER_MOVES) - 1)

    # 3. Killer Moves
    if move[:5] == KILLER_MOVES[killer_depth][0]:
        return 900000

    if move[:5] == KILLER_MOVES[killer_depth][1]:
        return 800000

    # 4. History Heuristic
    history_score = HISTORY_TABLE[piece][dst_r][dst_c]

    # Cap at 700k to stay below killers
    return min(history_score, 700000)

# def minimax(board: np.ndarray, depth: int, alpha: float, beta: float, maximizing_player: bool , ply: int) -> float:
#     global STATS , KILLER_MOVES, HISTORY_TABLE
#     STATS["nodes"] += 1
    
#     if depth == 0:
#         return evaluate(board)
        
#     legal_moves = get_all_moves(board, maximizing_player)

#     if not legal_moves:
#         # Terminal state: Checkmate or Stalemate
#         if is_in_check(board, maximizing_player):
#             # Prefer faster mates by incorporating depth: deeper = less desirable
#             return -(99999 + depth) if maximizing_player else (99999 + depth)
#         return 0.0  # Stalemate

#     legal_moves.sort(key=lambda m: score_move_for_ordering(m, board, ply), reverse=True)

#     if maximizing_player:
#         max_eval = -float('inf')
#         for move in legal_moves:
#             new_board = apply_move(board, move[0], move[1], move[2], move[3], move[4], move[5])
#             eval_score = minimax(new_board, depth - 1, alpha, beta, False , ply +1)
#             max_eval = max(max_eval, eval_score)
#             alpha = max(alpha, eval_score)
#             if beta <= alpha:
#                 STATS["cutoffs"] += 1
#                 break # Beta cutoff
#         return max_eval
#     else:
#         min_eval = float('inf')
#         for move in legal_moves:
#             new_board = apply_move(board, move[0], move[1], move[2], move[3], move[4], move[5])
#             eval_score = minimax(new_board, depth - 1, alpha, beta, True)
#             min_eval = min(min_eval, eval_score)
#             beta = min(beta, eval_score)
#             if beta <= alpha:
#                 STATS["cutoffs"] += 1
#                 break # Alpha cutoff
#         return min_eval


#============================ UPDATED minimax with depth-aware move ordering and killer move updates ============================
def minimax(board: np.ndarray, depth: int, alpha: float, beta: float, maximizing_player: bool, ply: int) -> float:
    global STATS, KILLER_MOVES, HISTORY_TABLE
    STATS["nodes"] += 1
    
    if depth == 0:
        return evaluate(board)
        
    legal_moves = get_all_moves(board, maximizing_player)
    if not legal_moves:
        if is_in_check(board, maximizing_player):
            return -(99999 + depth) if maximizing_player else (99999 + depth)
        return 0.0

    # Sort using our new depth-aware scoring
    legal_moves.sort(key=lambda m: score_move_for_ordering(m, board, ply), reverse=True)

    if maximizing_player:
        max_eval = -float('inf')
        for move in legal_moves:
            new_board = apply_move(board, *move)
            eval_score = minimax(new_board, depth - 1, alpha, beta, False, ply + 1)
            
            if eval_score > max_eval:
                max_eval = eval_score
            alpha = max(alpha, eval_score)
            
            if beta <= alpha:
                # --- HEURISTIC UPDATE ON CUTOFF ---
                # Only store non-captures as killers
                if board[move[3]][move[4]] == EMPTY:
                    if move[:5] != KILLER_MOVES[ply][0]:
                        KILLER_MOVES[ply][1] = KILLER_MOVES[ply][0]
                        KILLER_MOVES[ply][0] = move[:5]
                    
                    # History bonus based on depth squared (deeper = better)
                    HISTORY_TABLE[move[0]][move[3]][move[4]] += depth * depth
                
                STATS["cutoffs"] += 1
                break
        return max_eval
    else:
        min_eval = float('inf')
        for move in legal_moves:
            new_board = apply_move(board, *move)
            eval_score = minimax(new_board, depth - 1, alpha, beta, True, ply + 1)
            if eval_score < min_eval:
                min_eval = eval_score
            beta = min(beta, eval_score)
            if beta <= alpha:
                # --- HEURISTIC UPDATE ON CUTOFF ---
                if board[move[3]][move[4]] == EMPTY:
                    if move[:5] != KILLER_MOVES[ply][0]:
                        KILLER_MOVES[ply][1] = KILLER_MOVES[ply][0]
                        KILLER_MOVES[ply][0] = move[:5]
                    
                    HISTORY_TABLE[move[0]][move[3]][move[4]] += depth * depth
                
                STATS["cutoffs"] += 1
                return beta
        return min_eval


#============================ UPDATED get_best_move with depth-aware move ordering ============================
# def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
#     global STATS , HISTORY_TABLE
#     # Reset stats for the new turn
#     STATS["nodes"] = 0
#     STATS["cutoffs"] = 0
    
#     SEARCH_DEPTH = 5 
#     start_time = time.time()
    
#     legal_moves = get_all_moves(board, playing_white)
    
#     # T2: Sorting at the root is the most important sort of the whole turn!
#     legal_moves.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)
    
#     if not legal_moves:
#         return None
        
#     best_move = None
#     best_val = -float('inf') if playing_white else float('inf')
#     alpha = -float('inf')
#     beta = float('inf')
    
#     for move in legal_moves:
#         new_board = apply_move(board, *move)
#         # Search the next level (ply 1)
#         move_val = minimax(new_board, SEARCH_DEPTH - 1, alpha, beta, not playing_white, 1)

#         if playing_white:
#             if move_val > best_val:
#                 best_val = move_val
#                 best_move = move
#             # Update alpha so minimax knows the "floor" for the next branch
#             alpha = max(alpha, best_val)
#         else:
#             if move_val < best_val:
#                 best_val = move_val
#                 best_move = move
#             # Update beta so minimax knows the "ceiling" for the next branch
#             beta = min(beta, best_val)

#     # Telemetry
#     STATS["time_spent"] = time.time() - start_time
#     STATS["eval_score"] = best_val
#     nps = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0
    
#     print(f"Depth: {SEARCH_DEPTH} | Eval: {STATS['eval_score']:.1f} | "
#           f"Nodes: {STATS['nodes']} | Cutoffs: {STATS['cutoffs']} | "
#           f"NPS: {nps} | Time: {STATS['time_spent']:.2f}s")

#     HISTORY_TABLE//=2 # Age the history table to prevent overflow and adapt to new game phases
#     return format_move(*best_move) if best_move else None

#=============================== UPDATED get_best_move with depth-aware move ordering and killer move and ID ============================

# Global to track positions in the current actual game to avoid draws
GAME_HISTORY = [] 

def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
    global STATS, HISTORY_TABLE, KILLER_MOVES
    
    # --- 1. Configuration & Reset ---
    TIME_LIMIT = 2.0  
    MAX_DEPTH = 10    
    start_time = time.time()
    
    # Reset per-turn stats
    STATS["nodes"] = 0
    STATS["cutoffs"] = 0
    
    best_move_so_far = None
    best_val_so_far = 0.0
    completed_depth = 0
    
    # Clear Killer moves for the new turn
    KILLER_MOVES = [[None, None] for _ in range(64)]

    legal_moves = get_all_moves(board, playing_white)
    if not legal_moves:
        return None

    # --- 2. Iterative Deepening Loop ---
    for current_search_depth in range(1, MAX_DEPTH + 1):
        # Sort moves based on previous depth's results or heuristics
        legal_moves.sort(key=lambda m: score_move_for_ordering(m, board, 0), reverse=True)
        
        temp_best_move = None
        temp_best_val = -float('inf') if playing_white else float('inf')
        alpha = -float('inf')
        beta = float('inf')

        try:
            for move in legal_moves:
                # Time Check: Stop if we are past 90% of our budget
                if time.time() - start_time > TIME_LIMIT * 0.9:
                    raise TimeoutError
                
                new_board = apply_move(board, *move)
                move_val = minimax(new_board, current_search_depth - 1, alpha, beta, not playing_white, 1)

                if playing_white:
                    if move_val > temp_best_val:
                        temp_best_val = move_val
                        temp_best_move = move
                    alpha = max(alpha, temp_best_val)
                else:
                    if move_val < temp_best_val:
                        temp_best_val = move_val
                        temp_best_move = move
                    beta = min(beta, temp_best_val)

            # --- 3. Success: Update results for this depth ---
            best_move_so_far = temp_best_move
            best_val_so_far = temp_best_val
            completed_depth = current_search_depth
            
            # Update best move to the front of legal_moves for the next iteration
            if best_move_so_far in legal_moves:
                legal_moves.remove(best_move_so_far)
                legal_moves.insert(0, best_move_so_far)

            # Exit early if we found a forced win
            if abs(best_val_so_far) > 90000:
                break

        except TimeoutError:
            # Drop out of the ID loop but keep the best move from the last FULL depth
            break

    # --- 4. Final Telemetry (Consolidated) ---
    STATS["time_spent"] = time.time() - start_time
    STATS["eval_score"] = best_val_so_far
    STATS["depth_reached"] = completed_depth
    
    nps = int(STATS["nodes"] / STATS["time_spent"]) if STATS["time_spent"] > 0 else 0

    print(
        f"Depth: {STATS['depth_reached']} | "
        f"Eval: {STATS['eval_score']:.1f} | "
        f"Nodes: {STATS['nodes']} | "
        f"Cutoffs: {STATS['cutoffs']} | "
        f"NPS: {nps} | "
        f"Time: {STATS['time_spent']:.2f}s"
    )

    # Age History Table
    HISTORY_TABLE //= 2
    
    return format_move(*best_move_so_far) if best_move_so_far else None


# ---------------------------------------------------------------------------
# Quick smoke-test  
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Example: standard-ish starting position on a 6x6 board
    # White pieces on rows 4-5, Black pieces on rows 0-1
    initial_board = np.array([
        [ 2,  3,  4,  5,  3,  2],   # Row 1 (A1–F1) — White back rank
        [ 1,  1,  1,  0,  1,  1],   # Row 2         — White pawns
        [ 0,  0,  0,  0,  0,  0],   # Row 3
        [ 0,  0,  0,  0,  0,  0],   # Row 4
        [ 6,  6,  6,  9,  6,  6],   # Row 5         — Black pawns
        [ 7,  8,  0, 10,  8,  7],   # Row 6 (A6–F6) — Black back rank
    ], dtype=int)

    print("Board:\n", initial_board)
    move = get_best_move(initial_board, playing_white=True)
    print("Best move for White:", move)
