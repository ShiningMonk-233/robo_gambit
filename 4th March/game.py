import numpy as np
import copy
import matplotlib.pyplot as plt

# ==========================
# 1. CONSTANTS & PIECE VALUES
# ==========================
BOARD_SIZE = 6

# RoboGambit IDs: 1-5 (White), 6-10 (Black)
PIECE_VALUES = {
    1: 100, 6: -100,    # Pawn
    2: 320, 7: -320,    # Knight
    3: 330, 8: -330,    # Bishop
    4: 900, 9: -900,    # Queen
    5: 20000, 10: -20000 # King
}

# 6x6 Piece-Square Table (White Pawn perspective)
# Higher values encourage pawns to move forward
PAWN_TABLE = np.array([
    [ 0,  0,  0,  0,  0,  0],
    [ 5, 10, 10, 10, 10,  5],
    [ 1,  2,  5,  5,  2,  1],
    [ 0,  0,  0,  0,  0,  0],
    [-1, -2, -2, -2, -2, -1],
    [ 0,  0,  0,  0,  0,  0]
])

# ==========================
# 2. EVALUATION FUNCTION
# ==========================
def evaluate(board):
    score = 0
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece == 0: continue
            
            # Base Material
            score += PIECE_VALUES[piece]
            
            # Positional Heuristics
            if piece == 1: # White Pawn
                score += PAWN_TABLE[r][c]
            elif piece == 6: # Black Pawn (table flipped)
                score -= PAWN_TABLE[5-r][c]
                
    return score

# ==========================
# 3. MOVE GENERATION (WHITE VS BLACK LOGIC)
# ==========================
def get_all_moves(board, is_white):
    moves = []
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece == 0: continue
            if is_white and 1 <= piece <= 5:
                moves += generate_piece_moves(board, r, c, piece, True)
            elif not is_white and 6 <= piece <= 10:
                moves += generate_piece_moves(board, r, c, piece, False)
    return moves

def generate_piece_moves(board, r, c, piece, is_white):
    moves = []
    enemy_min, enemy_max = (6, 10) if is_white else (1, 5)
    friend_min, friend_max = (1, 5) if is_white else (6, 10)

    def is_enemy(target): return enemy_min <= target <= enemy_max
    def is_friend(target): return friend_min <= target <= friend_max

    # PAWN: White moves +1 row, Black moves -1 row
    if piece == 1 or piece == 6:
        direction = 1 if is_white else -1
        nr = r + direction
        if 0 <= nr < 6:
            # Move forward one step
            if board[nr][c] == 0:
                moves.append((r, c, nr, c))
            # Diagonal captures
            for dc in [-1, 1]:
                nc = c + dc
                if 0 <= nc < 6 and is_enemy(board[nr][nc]):
                    moves.append((r, c, nr, nc))

    # KNIGHT
    elif piece == 2 or piece == 7:
        for dr, dc in [(2,1),(2,-1),(-2,1),(-2,-1),(1,2),(1,-2),(-1,2),(-1,-2)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < 6 and 0 <= nc < 6 and not is_friend(board[nr][nc]):
                moves.append((r,c,nr,nc))

    # SLIDERS (Bishop, Queen, King)
    elif piece in [3, 8, 4, 9, 5, 10]:
        if piece in [3, 8]: # Bishop
            dirs = [(-1,-1),(-1,1),(1,-1),(1,1)]; limit = 6
        elif piece in [5, 10]: # King
            dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]; limit = 1
        else: # Queen
            dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]; limit = 6

        for dr, dc in dirs:
            for i in range(1, limit + 1):
                nr, nc = r + dr*i, c + dc*i
                if 0 <= nr < 6 and 0 <= nc < 6:
                    if board[nr][nc] == 0:
                        moves.append((r, c, nr, nc))
                    elif is_enemy(board[nr][nc]):
                        moves.append((r, c, nr, nc))
                        break
                    else: break
                else: break
    return moves

# ==========================
# 4. PROMOTION (RESURRECTION)
# ==========================
def get_lost_pieces(board, is_white):
    start_set = {2:1, 3:1, 4:1} if is_white else {7:1, 8:1, 9:1}
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p in start_set: start_set[p] -= 1
    return [p for p, count in start_set.items() if count > 0]

def make_move(board, move):
    r1, c1, r2, c2 = move
    new_board = copy.deepcopy(board)
    piece = new_board[r1][c1]
    is_white_piece = 1 <= piece <= 5
    
    new_board[r2][c2] = piece
    new_board[r1][c1] = 0
    
    # Promotion check
    prom_rank = 5 if is_white_piece else 0
    if (piece == 1 or piece == 6) and r2 == prom_rank:
        lost = get_lost_pieces(board, is_white_piece)
        if lost:
            # Promote to strongest captured piece
            new_board[r2][c2] = max(lost, key=lambda x: abs(PIECE_VALUES[x]))
    return new_board

# ==========================
# 5. SEARCH (ALPHA-BETA)
# ==========================
def minimax(board, depth, alpha, beta, is_white):
    if depth == 0: return evaluate(board), None
    moves = get_all_moves(board, is_white)
    if not moves: return evaluate(board), None

    best_m = None
    if is_white:
        max_ev = -float('inf')
        for m in moves:
            ev, _ = minimax(make_move(board, m), depth-1, alpha, beta, False)
            if ev > max_ev:
                max_ev, best_m = ev, m
            alpha = max(alpha, ev)
            if beta <= alpha: break
        return max_ev, best_m
    else:
        min_ev = float('inf')
        for m in moves:
            ev, _ = minimax(make_move(board, m), depth-1, alpha, beta, True)
            if ev < min_ev:
                min_ev, best_m = ev, m
            beta = min(beta, ev)
            if beta <= alpha: break
        return min_ev, best_m

# ==========================
# 6. VISUALIZATION
# ==========================


def draw_board(board, move=None):
    fig, ax = plt.subplots(figsize=(5,5))
    ax.set_xlim(0, 6); ax.set_ylim(0, 6)
    
    # Draw Grid
    for i in range(7):
        ax.plot([0, 6], [i, i], color='black', linewidth=1)
        ax.plot([i, i], [0, 6], color='black', linewidth=1)

    # Label Coordinates
    files = "ABCDEF"
    for i in range(6):
        ax.text(i+0.5, -0.3, files[i], ha='center')
        ax.text(-0.3, i+0.5, str(i+1), va='center')

    # Draw Pieces
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            if p != 0:
                color = 'blue' if p <= 5 else 'red'
                ax.text(c+0.5, r+0.5, str(int(p)), ha='center', va='center', 
                        fontsize=12, fontweight='bold', color=color)

    if move:
        r1, c1, r2, c2 = move
        ax.add_patch(plt.Circle((c1+0.5, r1+0.5), 0.3, color='green', fill=False, lw=2))
        ax.add_patch(plt.Circle((c2+0.5, r2+0.5), 0.3, color='orange', fill=False, lw=2))

    plt.gca().set_aspect('equal')
    plt.title("RoboGambit 6x6 State")
    plt.show()

def format_move_string(board, move):
    r1, c1, r2, c2 = move
    p_id = int(board[r1][c1])
    files = "ABCDEF"
    return f"{p_id}:{files[c1]}{r1+1}->{files[c2]}{r2+1}"

# ==========================
# 7. EXECUTION
# ==========================
if __name__ == "__main__":
    # Setup test board
    board = np.zeros((6, 6))
    board[0][2] = 5  # White King C1
    board[5][2] = 10 # Black King C6
    board[4][2] = 6  # Black Pawn C5
    board[3][4] = 9  # Black Queen E4
    board[0][5] = 4  # White Queen F1
    board[4][3] = 6  # Black Pawn D5
    board[4][1] = 6  # Black Pawn B5

    print("Searching for best White move...")
    score_w, move_w = minimax(board, 4, -float('inf'), float('inf'), False)
    
    if move_w:
        print("Recommended Move:", format_move_string(board, move_w))
        draw_board(board, move_w)
    else:
        print("No moves available.")