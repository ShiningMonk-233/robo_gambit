import json
import os

# --- Visual Settings ---
PIECE_SYMBOLS = {
    0: ".",
    1: "♙", 2: "♘", 3: "♗", 4: "♕", 5: "♔",  # White
    6: "♟", 7: "♞", 8: "♝", 9: "♛", 10: "♚"   # Black
}

# ANSI Colors for Terminal
W_COLOR = "\033[93m"  # Yellow/White for White pieces
B_COLOR = "\033[94m"  # Blue/Dark for Black pieces
RESET_COLOR = "\033[0m"

def print_board(board_state):
    print("   A  B  C  D  E  F")
    print("  ------------------")
    for r_idx, row in enumerate(board_state):
        row_str = f"{r_idx + 1} |"
        for col_idx, piece in enumerate(row):
            symbol = PIECE_SYMBOLS.get(piece, "?")
            
            # Apply color
            if 1 <= piece <= 5:
                symbol = f"{W_COLOR}{symbol}{RESET_COLOR}"
            elif 6 <= piece <= 10:
                symbol = f"{B_COLOR}{symbol}{RESET_COLOR}"
                
            row_str += f" {symbol} "
        print(row_str)
    print("  ------------------")

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def visualize_game(json_file_path):
    try:
        with open(json_file_path, 'r') as f:
            game_data = json.load(f)
    except FileNotFoundError:
        print(f"Could not find the file: {json_file_path}")
        return
    except json.JSONDecodeError:
        print(f"Error decoding JSON in file: {json_file_path}")
        return

    moves = game_data.get("moves", [])
    if not moves:
        print("No moves found in the JSON file.")
        return

    current_idx = 0
    total_moves = len(moves)

    while True:
        clear_screen()
        move_data = moves[current_idx]
        
        # --- Header ---
        print(f"=========================================")
        print(f" RoboGambit Game Visualizer (Game ID: {game_data.get('game_id', '?')})")
        print(f"=========================================")
        print(f" Move: {move_data['move_num']} | Turn: {move_data['side']} ")
        print(f" Played: {move_data['move']}")
        print(f"=========================================\n")
        
        # --- Board ---
        print_board(move_data['board_state'])
        
        # --- Engine Stats ---
        print("\n--- Engine Stats ---")
        print(f" Eval:   {move_data['eval']:.1f}")
        print(f" Depth:  {move_data['depth']}")
        print(f" Time:   {move_data['time_spent']:.3f}s")
        print(f" Nodes:  {move_data['nodes']} (NPS: {move_data['nps']})")
        print(f" Cutoffs:{move_data['alpha_beta_cutoffs']}")
        print(f" PV:     {move_data.get('principal_variation', 'N/A')}\n")
        
        # --- Navigation ---
        print(f"--- [Ply {current_idx + 1}/{total_moves}] ---")
        print("Controls: [n] Next, [p] Prev, [q] Quit")
        cmd = input("Command: ").strip().lower()

        if cmd == 'n' or cmd == '':
            if current_idx < total_moves - 1:
                current_idx += 1
            else:
                print("End of game reached.")
                input("Press Enter to continue...")
        elif cmd == 'p':
            if current_idx > 0:
                current_idx -= 1
        elif cmd == 'q':
            break

if __name__ == "__main__":
    # Create a dummy JSON file to run if one doesn't exist
    json_filename = "Logs_robogambit/7th March/logs_5/game_1_20260310_002614.json"
    
    print(f"Looking for '{json_filename}' in the current directory...")
    
    # You can change 'game_log.json' to whatever your actual log file is named
    visualize_game(json_filename)