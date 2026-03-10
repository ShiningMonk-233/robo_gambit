import numpy as np
import time
import sys
import os
import json

# --- 1. Load the C++ Engine ---
print("[Arena] Loading C++ Engine...")
try:
    import game as cpp_engine
    print("[Arena] Loaded C++ Engine (game.py) successfully.")
except ImportError as e:
    print(f"[Arena] Failed to load game.py: {e}")
    sys.exit(1)

# --- 2. Board & Move Helpers ---
PIECE_SYMBOLS = {
    0: ".",
    1: "♙", 2: "♘", 3: "♗", 4: "♕", 5: "♔",
    6: "♟", 7: "♞", 8: "♝", 9: "♛", 10: "♚"
}

W_COLOR = "\033[93m"  
B_COLOR = "\033[94m"  
RESET = "\033[0m"

def print_board(board):
    print("\n   A B C D E F")
    print("  ------------")
    for r in range(5, -1, -1):
        row_str = f"{r + 1} |"
        for c in range(6):
            p = board[r][c]
            sym = PIECE_SYMBOLS.get(p, "?")
            if 1 <= p <= 5:   sym = f"{W_COLOR}{sym}{RESET}"
            elif 6 <= p <= 10: sym = f"{B_COLOR}{sym}{RESET}"
            row_str += f"{sym} "
        print(row_str)
    print("  ------------\n")

def apply_move(board, move_str):
    if not move_str or move_str == "NONE":
        return False

    piece_part, rest = move_str.split(':')
    piece = int(piece_part)

    promo = None
    if '=' in rest:
        path_part, promo_part = rest.split('=')
        promo = int(promo_part)
    else:
        path_part = rest

    src_str, dst_str = path_part.split('->')

    def parse_sq(sq):
        col = ord(sq[0]) - ord('A')
        row = int(sq[1]) - 1
        return row, col

    sr, sc = parse_sq(src_str)
    dr, dc = parse_sq(dst_str)

    board[sr][sc] = 0
    board[dr][dc] = promo if promo else piece
    return True


# --- 3. The Match Configuration ---
WHITE_NAME = "C++ Engine (White)"
BLACK_NAME = "C++ Engine (Black)"

# Both sides use the exact same highly optimized C++ function
WHITE_FUNC = cpp_engine.get_best_move
BLACK_FUNC = cpp_engine.get_best_move

def run_match():
    print(f"\n=============================================")
    print(f" THE ARENA: {WHITE_NAME} vs {BLACK_NAME}")
    print(f"=============================================")

    # Using the tournament test seed
    seed_1 = np.array([
        [2, 3, 4, 5, 3, 2],
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 6, 6, 6],
        [7, 8, 9,10, 8, 7]
    ], dtype=np.int32)

    board = seed_1.copy()

    playing_white = True
    max_plies = 150
    
    white_time_total = 0.0
    black_time_total = 0.0

    # --- JSON Logging Setup ---
    game_log = {
        "game_id": int(time.time()),
        "final_result": "*",
        "moves": []
    }

    print_board(board)

    final_result = "D" # Default to Draw

    for ply in range(max_plies):
        turn_name = WHITE_NAME if playing_white else BLACK_NAME
        turn_func = WHITE_FUNC if playing_white else BLACK_FUNC
        side_str = "White" if playing_white else "Black"
        
        print(f"--- Ply {ply + 1}: {turn_name} is thinking... ---")
        
        t0 = time.time()
        search_board = board.copy()
        
        # Request Move
        move_str = turn_func(search_board, playing_white)
        
        t1 = time.time()
        elapsed = t1 - t0

        if playing_white:
            white_time_total += elapsed
        else:
            black_time_total += elapsed

        if not move_str or move_str == "NONE":
            winner = BLACK_NAME if playing_white else WHITE_NAME
            final_result = "0-1" if playing_white else "1-0"
            print(f"\n[!] {turn_name} returned NO MOVE (Checkmate or Stalemate).")
            print(f"[!] {winner} wins the match!")
            break
            
        print(f"-> {turn_name} plays: {move_str} (Time: {elapsed:.3f}s)")
        
        # Apply move to the board
        success = apply_move(board, move_str)
        if not success:
            print(f"[!] CRITICAL ERROR: {turn_name} returned an invalid move format: {move_str}")
            final_result = "Error"
            break
            
        print_board(board)
        
        # Log the move for the visualizer
        game_log["moves"].append({
            "move_num": (ply // 2) + 1,
            "side": side_str,
            "move": move_str,
            "board_state": board.tolist(),
            "eval": 0.0,
            "depth": 0,
            "nodes": 0,
            "nps": 0,
            "time_spent": elapsed,
            "alpha_beta_cutoffs": 0,
            "principal_variation": "N/A"
        })
        
        playing_white = not playing_white
        time.sleep(0.1)
        
    else:
        print("\n[!] Match ended in a draw (Max move limit reached).")
        final_result = "1/2-1/2"

    print(f"\n--- Final Time Stats ---")
    print(f"{WHITE_NAME} Total Think Time: {white_time_total:.2f}s")
    print(f"{BLACK_NAME} Total Think Time: {black_time_total:.2f}s")

    # --- Save JSON Log ---
    game_log["final_result"] = final_result
    log_filename = "cpp_arena_log.json"
    with open(log_filename, "w") as f:
        json.dump(game_log, f, indent=4)
    print(f"\n[+] Match log successfully saved to {log_filename}")

if __name__ == "__main__":
    run_match()