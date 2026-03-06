import numpy as np
import time
import math
import json
import os
from datetime import datetime

# Import the engines
# For self-play testing, both point to game.py.
# To benchmark a patch, replace `test` with: import test_engine as test
import new as base
import newspeed as test

# ---------------------------------------------------------
# 1. The Elo Evaluator (Integrated)
# ---------------------------------------------------------
def evaluate_patch(wins: int, losses: int, draws: int, baseline_elo: float = 1200.0):
    total_games = wins + losses + draws
    if total_games == 0:
        return baseline_elo

    score = wins + (draws * 0.5)
    win_percentage = score / total_games

    # 1. Calculate the Instant Elo Difference
    if win_percentage == 1.0:
        elo_diff = 400.0
    elif win_percentage == 0.0:
        elo_diff = -400.0
    else:
        elo_diff = -400 * math.log10((1 / win_percentage) - 1)

    # 2. Calculate Final Absolute Elo
    test_elo = baseline_elo + elo_diff

    # 3. Apply the 6-4 Decision Matrix
    if win_percentage < 0.5:
        status, action = "Regression", "REJECT: Revert the patch."
    elif 0.5 <= win_percentage < 0.6:
        status, action = "Inconclusive", "TRASH: No statistically significant improvement."
    elif 0.6 <= win_percentage < 0.7:
        status, action = "Slight Improvement", "VERIFY: Run 20 more games to confirm."
    elif 0.7 <= win_percentage < 0.8:
        status, action = "Likely Stronger", "MERGE: Solid improvement verified."
    else:
        status, action = "Massive Success", "MERGE IMMEDIATELY: Outstanding Elo gain."

    # 4. Print the formatted report
    print("\n" + "=" * 50)
    print(f"🏆 TOURNAMENT RESULTS: {wins}W - {losses}L - {draws}D")
    print(f"📈 WIN RATE:     {win_percentage * 100:.1f}%")
    print(f"🤖 BASELINE ELO: {baseline_elo:.1f}")
    print(f"🚀 TEST ELO:     {test_elo:.1f}  ({elo_diff:+.1f} Elo)")
    print(f"📊 STATUS:       {status}")
    print(f"🛑 ACTION:       {action}")
    print("=" * 50 + "\n")
    
    return test_elo

# ---------------------------------------------------------
# 2. Board state and Move Parsing Helpers
# ---------------------------------------------------------
def parse_and_apply_move(board: np.ndarray, move_str: str) -> np.ndarray:
    """Parses '1:A2->A3' or '1:A5->A6=4' (promotion) and updates the board array."""
    # Split "1:A2->A3" into piece and coordinates
    piece_str, coords = move_str.split(':')
    # Check for promotion suffix e.g. "A5->A6=4"
    promo_piece = None
    if '=' in coords:
        coords, promo_str = coords.split('=')
        promo_piece = int(promo_str)
    src_str, dst_str = coords.split('->')

    # Convert 'A2' to indices
    col_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
    src_c, src_r = col_map[src_str[0].upper()], int(src_str[1]) - 1
    dst_c, dst_r = col_map[dst_str[0].upper()], int(dst_str[1]) - 1

    new_board = board.copy()
    new_board[src_r][src_c] = 0
    new_board[dst_r][dst_c] = promo_piece if promo_piece is not None else int(piece_str)
    return new_board

# ---------------------------------------------------------
# 3. Game Loop
# ---------------------------------------------------------
def play_game(white_engine, black_engine, starting_board: np.ndarray, game_id: int, max_moves=100) -> str:
    """Plays a single game and returns 'W' (White wins), 'B' (Black wins), or 'D' (Draw)."""
    # Reset full engine state (GAME_HISTORY, KILLER_MOVES, HISTORY_TABLE) between games.
    for engine in (white_engine, black_engine):
        if hasattr(engine, 'reset_game'):
            engine.reset_game()
        elif hasattr(engine, 'GAME_HISTORY'):
            engine.GAME_HISTORY.clear()
    
    board = starting_board.copy()
    history = []
    
    for move_num in range(max_moves):
        w_move = white_engine.get_best_move(board, playing_white=True)

        if w_move is None:
            result = 'B' if white_engine.is_in_check(board, True) else 'D'
            save_game_log(game_id, history, result)
            return result

        # Capture telemetry from the global STATS in game.py
        w_stats = white_engine.STATS
        history.append({
            "move_num": move_num + 1,
            "side": "White",
            "move": w_move,
            "board_state": board.tolist(),
            "eval": w_stats.get("eval_score", 0.0),
            "depth": w_stats.get("depth_reached", 0),
            "nodes": w_stats.get("nodes", 0),
            "nps": w_stats.get("nps", 0),
            "time_spent": w_stats.get("time_spent", 0.0),
            "alpha_beta_cutoffs": w_stats.get("cutoffs", 0),
            "principal_variation": w_stats.get("pv", ""),
            "terminal_string": w_stats.get("terminal_output", "")
        })
        board = parse_and_apply_move(board, w_move)

        # Black's turn
        b_move = black_engine.get_best_move(board, playing_white=False)

        if b_move is None:
            result = 'W' if black_engine.is_in_check(board, False) else 'D'
            save_game_log(game_id, history, result)
            return result

        b_stats = black_engine.STATS
        history.append({
            "move_num": move_num + 1,
            "side": "Black",
            "move": b_move,
            "board_state": board.tolist(),
            "eval": b_stats.get("eval_score", 0.0),
            "depth": b_stats.get("depth_reached", 0),
            "nodes": b_stats.get("nodes", 0),
            "nps": b_stats.get("nps", 0),
            "time_spent": b_stats.get("time_spent", 0.0),
            "alpha_beta_cutoffs": b_stats.get("cutoffs", 0),
            "principal_variation": b_stats.get("pv", ""),
            "terminal_string": b_stats.get("terminal_output", "")
        })
        board = parse_and_apply_move(board, b_move)

    # If max moves reached without a mate, log and call it a draw
    save_game_log(game_id, history, 'D')
    return 'D'

def save_game_log(game_id, history, result):
    """Saves the history to a unique JSON file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"logs/game_{game_id}_{timestamp}.json"
    
    # Ensure logs directory exists
    os.makedirs("logs", exist_ok=True)
    
    data = {
        "game_id": game_id,
        "final_result": result,
        "moves": history
    }
    
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Log saved to {filename}")

# ---------------------------------------------------------
# 4. Tournament Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    # 5 Fixed Fischer Random-esque 6x6 Seeded Positions
    # Seed 1: Standard setup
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

    wins = 0
    losses = 0
    draws = 0
    
    print("Starting 10-Game Verification Batch...")
    start_time = time.time()

    for i, board in enumerate(seeds):
        print(f"\n--- Board Seed {i+1} ---")
        game_base_id = i * 2  # Each seed produces 2 games

        # Game A: Test Engine is White
        res_A = play_game(white_engine=test, black_engine=base, starting_board=board, game_id=game_base_id + 1)
        if res_A == 'W':
            wins += 1
            print("Game 1 (Test=White): TEST WINS")
        elif res_A == 'B':
            losses += 1
            print("Game 1 (Test=White): BASELINE WINS")
        else:
            draws += 1
            print("Game 1 (Test=White): DRAW")

        # Game B: Test Engine is Black
        res_B = play_game(white_engine=base, black_engine=test, starting_board=board, game_id=game_base_id + 2)
        if res_B == 'B':
            wins += 1
            print("Game 2 (Test=Black): TEST WINS")
        elif res_B == 'W':
            losses += 1
            print("Game 2 (Test=Black): BASELINE WINS")
        else:
            draws += 1
            print("Game 2 (Test=Black): DRAW")

    elapsed_time = time.time() - start_time
    print(f"\nBatch completed in {elapsed_time:.1f} seconds.")

    # Calculate Elo and Print Final Decision
    evaluate_patch(wins, losses, draws, baseline_elo=1200.0)