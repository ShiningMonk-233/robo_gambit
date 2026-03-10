import numpy as np
import time
import json
import os
import sys
from datetime import datetime

# --- 1. Load the C++ Engine ---
print("Loading C++ Engine...")
try:
    import game as cpp_engine
    print("[+] Loaded C++ Engine (game.py) successfully.")
except ImportError as e:
    print(f"[-] Failed to load game.py: {e}")
    sys.exit(1)

# --- 2. Chess Logic Helpers ---
def parse_and_apply_move(board: np.ndarray, move_str: str) -> np.ndarray:
    if not move_str or move_str == "NONE":
        return board

    piece_str, coords = move_str.split(':')
    promo_piece = None
    if '=' in coords:
        coords, promo_str = coords.split('=')
        promo_piece = int(promo_str)
    src_str, dst_str = coords.split('->')

    col_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
    src_c, src_r = col_map[src_str[0].upper()], int(src_str[1]) - 1
    dst_c, dst_r = col_map[dst_str[0].upper()], int(dst_str[1]) - 1

    new_board = board.copy()
    new_board[src_r][src_c] = 0
    new_board[dst_r][dst_c] = promo_piece if promo_piece is not None else int(piece_str)
    return new_board

def is_in_check(board: np.ndarray, playing_white: bool) -> bool:
    """Checks if the current player's King is under attack."""
    king_piece = 5 if playing_white else 10
    king_pos = np.where(board == king_piece)
    
    # If king was somehow captured (shouldn't happen in valid states)
    if len(king_pos[0]) == 0: 
        return False
        
    r, c = king_pos[0][0], king_pos[1][0]
    
    e_pawn, e_knight, e_bishop, e_queen, e_king = (6, 7, 8, 9, 10) if playing_white else (1, 2, 3, 4, 5)

    # 1. Pawns (White pawns move +1 row, Black pawns move -1 row)
    # If we are white, enemies are black, they attack from row r+1
    pawn_r = r + 1 if playing_white else r - 1
    for dc in [-1, 1]:
        nc = c + dc
        if 0 <= pawn_r < 6 and 0 <= nc < 6:
            if board[pawn_r][nc] == e_pawn: return True

    # 2. Knights
    knight_moves = [(-2,-1), (-2,1), (-1,-2), (-1,2), (1,-2), (1,2), (2,-1), (2,1)]
    for dr, dc in knight_moves:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 6 and 0 <= nc < 6:
            if board[nr][nc] == e_knight: return True

    # 3. Bishops & Queens (Diagonal)
    for dr, dc in [(-1,-1), (-1,1), (1,-1), (1,1)]:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 6 and 0 <= nc < 6:
            p = board[nr][nc]
            if p != 0:
                if p == e_bishop or p == e_queen: return True
                break
            nr += dr; nc += dc

    # 4. Queens (Orthogonal)
    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 6 and 0 <= nc < 6:
            p = board[nr][nc]
            if p != 0:
                if p == e_queen: return True
                break
            nr += dr; nc += dc

    # 5. King
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0: continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < 6 and 0 <= nc < 6:
                if board[nr][nc] == e_king: return True

    return False

# --- 3. The 5-Seed Tournament Loop ---
def run_self_play_tournament():

    seed_1 = np.array([
    [2, 3, 4, 5, 3, 2],
    [1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [6, 6, 6, 6, 6, 6],
    [7, 8, 9,10, 8, 7]
], dtype=int)
    
    seed_2 = np.array([
    [3, 2, 5, 4, 2, 3],
    [1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [6, 6, 6, 6, 6, 6],
    [8, 7,10, 9, 7, 8]
], dtype=int)
    
    seed_3 = np.array([
    [3, 2, 5, 2, 4, 3],
    [1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [6, 6, 6, 6, 6, 6],
    [8, 7,10, 7, 9, 8]
], dtype=int)
    
    seed_4 = np.array([
    [2, 4, 3, 5, 2, 3],
    [1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [6, 6, 6, 6, 6, 6],
    [7, 9, 8,10, 7, 8]
], dtype=int)
    
    seed_5 = np.array([
    [3, 4, 2, 5, 2, 3],
    [1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [6, 6, 6, 6, 6, 6],
    [8, 9, 7,10, 7, 8]
], dtype=int)
    
    seed_6 = np.array([
        [3, 5, 4, 3, 2, 2],  # B, K, Q, B, N, N
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [8, 10, 9, 8, 7, 7]
    ], dtype=int)
    
    seed_7 = np.array([
        [4, 3, 2, 2, 3, 5],  # Q, B, N, N, B, K
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [9, 8, 7, 7, 8, 10]
    ], dtype=int)
    
    seed_8 = np.array([
        [2, 2, 3, 5, 4, 3],  # N, N, B, K, Q, B
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [7, 7, 8, 10, 9, 8]
    ], dtype=int)
    
    seed_9 = np.array([
        [3, 2, 2, 4, 5, 3],  # B, N, N, Q, K, B
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [8, 7, 7, 9, 10, 8]
    ], dtype=int)
    
    seed_10 = np.array([
        [5, 3, 4, 2, 3, 2],  # K, B, Q, N, B, N
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [10, 8, 9, 7, 8, 7]
    ], dtype=int)

    seed_11 = np.array([
        [5, 3, 3, 4, 2, 2],  # K, B, B, Q, N, N
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [10, 8, 8, 9, 7, 7]
    ], dtype=int)
    
    # Seed 12: Bishops clustered on the absolute edge, Queen tucked in the opposite corner.
    seed_12 = np.array([
        [3, 3, 2, 5, 2, 4],  # B, B, N, K, N, Q
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [8, 8, 7, 10, 7, 9]
    ], dtype=int)
    
    # Seed 13: Centralized Bishops, Queen on the edge. A very solid, classical-feeling setup.
    seed_13 = np.array([
        [4, 2, 3, 3, 5, 2],  # Q, N, B, B, K, N
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [9, 7, 8, 8, 10, 7]
    ], dtype=int)
    
    # Seed 14: Symmetrical edge-clustering. Both Knights near the King, Bishops on the flank.
    seed_14 = np.array([
        [2, 5, 2, 4, 3, 3],  # N, K, N, Q, B, B
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [7, 10, 7, 9, 8, 8]
    ], dtype=int)
    
    # Seed 15: Extreme separation. King and Queen on opposite absolute corners.
    seed_15 = np.array([
        [5, 3, 2, 2, 3, 4],  # K, B, N, N, B, Q
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [10, 8, 7, 7, 8, 9]
    ], dtype=int)
    
    seeds = [seed_1, seed_2, seed_3, seed_4, seed_5] 
    os.makedirs("logs", exist_ok=True)

    for i, seed in enumerate(seeds):
        game_id = i + 1
        print(f"\n========================================")
        print(f" MATCH {game_id}: C++ vs C++")
        print(f"========================================")

        # Clear the python time-management memory so clocks reset
        if hasattr(cpp_engine, 'GAME_HISTORY'):
            cpp_engine.GAME_HISTORY.clear()

        board = seed.copy()
        playing_white = True
        history = []
        final_result = "1/2-1/2" # Default to draw

        for move_num in range(150): # Max 150 plies
            side_str = "White" if playing_white else "Black"
            print(f" M{game_id} | Ply {move_num+1} | {side_str} is thinking... ", end="", flush=True)

            t0 = time.time()
            move_str = cpp_engine.get_best_move(board.copy(), playing_white)
            elapsed = time.time() - t0

            # Checkmate / Stalemate Logic
            if not move_str or move_str == "NONE":
                if is_in_check(board, playing_white):
                    final_result = "0-1" if playing_white else "1-0"
                    winner = "Black" if playing_white else "White"
                    print(f"\n [!] CHECKMATE. {winner} wins!")
                else:
                    final_result = "1/2-1/2"
                    print(f"\n [!] STALEMATE. Game drawn.")
                break

            print(f"played {move_str} in {elapsed:.2f}s")
            
            # Apply move to get the new board state
            board = parse_and_apply_move(board, move_str)

            # Save frame for Visualizer
            history.append({
                "move_num": (move_num // 2) + 1,
                "side": side_str,
                "move": move_str,
                "board_state": board.tolist(),
                "eval": 0.0, "depth": 0, "nodes": 0, "nps": 0,
                "time_spent": elapsed, "alpha_beta_cutoffs": 0, "principal_variation": "N/A"
            })

            playing_white = not playing_white
        else:
            print(f"\n [!] Max moves reached. Drawn by rule.")

        # Dump JSON using the requested filename format
        log_data = {
            "game_id": game_id,
            "final_result": final_result,
            "moves": history
        }
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"logs/game_{game_id}_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(log_data, f, indent=4)
        print(f" [+] Match {game_id} saved to {filename}")

if __name__ == "__main__":
    run_self_play_tournament()