import numpy as np
import copy
import matplotlib.pyplot as plt

BOARD_SIZE = 6

# Piece values
PIECE_VALUES = {
    1: 1, 6: -1,      # Pawn
    2: 3, 7: -3,      # Knight
    3: 3.5, 8: -3.5,  # Bishop (slightly stronger)
    4: 9, 9: -9,      # Queen
    5: 1000, 10: -1000  # King
}

# ==========================
# Evaluation Function
# ==========================
def evaluate(board):
    score = 0
    total_pieces_on_board = 0

    # Material
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece in PIECE_VALUES:
                score += PIECE_VALUES[piece]
                total_pieces_on_board += 1

    # Mobility
    white_moves = len(get_all_moves(board, True))
    black_moves = len(get_all_moves(board, False))
    score += 0.1 * white_moves
    score -= 0.1 * black_moves

    score -= 0.5 * total_pieces_on_board

    return score


# ==========================
# Move Generation
# ==========================
def get_all_moves(board, is_white):
    moves = []
    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece == 0:
                continue

            if is_white and piece <= 5:
                moves += generate_piece_moves(board, r, c, piece, True)

            if not is_white and piece >= 6:
                moves += generate_piece_moves(board, r, c, piece, False)

    return moves


def generate_piece_moves(board, r, c, piece, is_white):
    moves = []

    def is_enemy(target):
        return target != 0 and ((is_white and target >= 6) or (not is_white and target <= 5))

    def is_friend(target):
        return target != 0 and ((is_white and target <= 5) or (not is_white and target >= 6))

    # Pawn
    if piece == 1 or piece == 6:
        direction = 1 if is_white else -1
        nr = r + direction

        if 0 <= nr < 6:
            if board[nr][c] == 0:
                moves.append((r,c,nr,c))
            for dc in [-1,1]:
                nc = c + dc
                if 0 <= nc < 6 and is_enemy(board[nr][nc]):
                    moves.append((r,c,nr,nc))

    # Knight
    elif piece == 2 or piece == 7:
        knight_moves = [
            (2,1),(2,-1),(-2,1),(-2,-1),
            (1,2),(1,-2),(-1,2),(-1,-2)
        ]
        for dr,dc in knight_moves:
            nr, nc = r+dr, c+dc
            if 0 <= nr < 6 and 0 <= nc < 6:
                if not is_friend(board[nr][nc]):
                    moves.append((r,c,nr,nc))

    # Bishop
    elif piece == 3 or piece == 8:
        directions = [(-1,-1),(-1,1),(1,-1),(1,1)]
        for dr,dc in directions:
            nr, nc = r+dr, c+dc
            while 0 <= nr < 6 and 0 <= nc < 6:
                if board[nr][nc] == 0:
                    moves.append((r,c,nr,nc))
                elif is_enemy(board[nr][nc]):
                    moves.append((r,c,nr,nc))
                    break
                else:
                    break
                nr += dr
                nc += dc

    # Queen
    elif piece == 4 or piece == 9:
        directions = [
            (-1,0),(1,0),(0,-1),(0,1),
            (-1,-1),(-1,1),(1,-1),(1,1)
        ]
        for dr,dc in directions:
            nr, nc = r+dr, c+dc
            while 0 <= nr < 6 and 0 <= nc < 6:
                if board[nr][nc] == 0:
                    moves.append((r,c,nr,nc))
                elif is_enemy(board[nr][nc]):
                    moves.append((r,c,nr,nc))
                    break
                else:
                    break
                nr += dr
                nc += dc

    # King
    elif piece == 5 or piece == 10:
        directions = [
            (-1,0),(1,0),(0,-1),(0,1),
            (-1,-1),(-1,1),(1,-1),(1,1)
        ]
        for dr,dc in directions:
            nr, nc = r+dr, c+dc
            if 0 <= nr < 6 and 0 <= nc < 6:
                if not is_friend(board[nr][nc]):
                    moves.append((r,c,nr,nc))

    return moves

# ==========================
# Promotion logic
# ==========================
def get_promotable_pieces(board, is_white):
    # Standard 6x6 starting set (Example: 1 King, 1 Queen, 1 Bishop, 1 Knight, 6 Pawns)
    # You can adjust these counts based on your specific 6x6 starting layout
    starting_counts = {2: 1, 3: 1, 4: 1} if is_white else {7: 1, 8: 1, 9: 1}
    
    current_counts = {}
    for r in range(6):
        for c in range(6):
            p = board[r][c]
            current_counts[p] = current_counts.get(p, 0) + 1
            
    # Find which major pieces are missing
    lost_pieces = []
    for p_type, count in starting_counts.items():
        if current_counts.get(p_type, 0) < count:
            lost_pieces.append(p_type)
    return lost_pieces

# ==========================
# Minimax with Alpha-Beta
# ==========================
def make_move(board, move):
    r1, c1, r2, c2 = move
    new_board = copy.deepcopy(board)
    piece = new_board[r1][c1]
    
    # Standard Move
    new_board[r2][c2] = piece
    new_board[r1][c1] = 0
    
    # Promotion Logic
    is_white = (piece == 1)
    promotion_rank = 5 if is_white else 0
    
    if (piece == 1 or piece == 6) and r2 == promotion_rank:
        lost = get_promotable_pieces(board, is_white)
        if lost:
            # Promote to the highest value piece available in the graveyard
            # (Sorts by PIECE_VALUES magnitude)
            best_promotion = max(lost, key=lambda x: abs(PIECE_VALUES[x]))
            new_board[r2][c2] = best_promotion
        # Note: If 'lost' is empty, it remains a pawn on the back rank
            
    return new_board


def minimax(board, depth, alpha, beta, is_white):
    if depth == 0:
        return evaluate(board), None

    moves = get_all_moves(board, is_white)
    if not moves:
        return evaluate(board), None

    best_move = None

    if is_white:
        max_eval = -float("inf")
        for move in moves:
            new_board = make_move(board, move)
            eval_score, _ = minimax(new_board, depth-1, alpha, beta, False)

            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move

            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break

        return max_eval, best_move

    else:
        min_eval = float("inf")
        for move in moves:
            new_board = make_move(board, move)
            eval_score, _ = minimax(new_board, depth-1, alpha, beta, True)

            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move

            beta = min(beta, eval_score)
            if beta <= alpha:
                break

        return min_eval, best_move


# ==========================
# Visualization
# ==========================
def draw_board(board, move=None):
    fig, ax = plt.subplots()

    for r in range(7):
        ax.plot([0,6],[r,r])
        ax.plot([r,r],[0,6])

    for r in range(6):
        for c in range(6):
            piece = board[r][c]
            if piece != 0:
                ax.text(c+0.5, r+0.5, str(piece),
                        ha='center', va='center', fontsize=14)

    if move:
        r1,c1,r2,c2 = move
        ax.add_patch(plt.Rectangle((c1,r1),1,1,fill=False,edgecolor='blue',linewidth=3))
        ax.add_patch(plt.Rectangle((c2,r2),1,1,fill=False,edgecolor='red',linewidth=3))

    ax.set_xlim(0,6)
    ax.set_ylim(0,6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    plt.gca().invert_yaxis()
    plt.show()


# ==========================
# Choose Move
# ==========================
def choose_move(board):
    score, move = minimax(board, 5, -float("inf"), float("inf"), True)
    return move



# ==========================
# Example Test
# ==========================
if __name__ == "__main__":
    board = np.zeros((6,6))

    # White
    board[0][2] = 5   # C1
    board[1][3] = 4   # D2

    # Black
    board[5][2] = 10  # C6
    board[4][3] = 9   # D5
    move2 = choose_move(board)

    print("Test Case 2 Move:", move2)
    draw_board(board, move2)