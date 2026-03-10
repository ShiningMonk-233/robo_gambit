import tkinter as tk
from tkinter import messagebox
import json
import os

# --- Constants & Settings ---
PIECE_SYMBOLS = {
    0: "",
    1: "♙", 2: "♘", 3: "♗", 4: "♕", 5: "♔",   # White
    6: "♟", 7: "♞", 8: "♝", 9: "♛", 10: "♚"    # Black
}

LIGHT_SQ = "#F0D9B5"
DARK_SQ  = "#B58863"
BG_COLOR = "#2C2F33"
FG_COLOR = "#FFFFFF"
FONT_BOARD = ("Helvetica", 36)
FONT_INFO  = ("Consolas", 12)

class ChessVisualizer:
    def __init__(self, root, json_file):
        self.root = root
        self.root.title("RoboGambit Game Visualizer")
        self.root.geometry("850x550")
        self.root.configure(bg=BG_COLOR)
        
        self.game_data = {}
        self.moves = []
        self.current_idx = 0
        
        self.load_data(json_file)
        self.build_ui()
        self.update_display()

    def load_data(self, json_file):
        if not os.path.exists(json_file):
            messagebox.showerror("Error", f"Could not find {json_file}")
            self.root.destroy()
            return
        
        with open(json_file, 'r') as f:
            self.game_data = json.load(f)
            self.moves = self.game_data.get("moves", [])
            
        if not self.moves:
            messagebox.showerror("Error", "No moves found in the JSON file.")
            self.root.destroy()

    def build_ui(self):
        # --- Main Layout ---
        self.main_frame = tk.Frame(self.root, bg=BG_COLOR)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # --- Left Panel (Board & Controls) ---
        self.left_panel = tk.Frame(self.main_frame, bg=BG_COLOR)
        self.left_panel.pack(side=tk.LEFT, fill=tk.Y)
        
        # The 6x6 Board
        self.board_frame = tk.Frame(self.left_panel, bg="black", bd=2)
        self.board_frame.pack()
        
        self.squares = [[None for _ in range(6)] for _ in range(6)]
        
        # Draw the board (Flipping so Row 0 (White) is at the bottom)
        for gui_r in range(6):
            r = 5 - gui_r  # Internal row index
            for c in range(6):
                bg_color = LIGHT_SQ if (r + c) % 2 != 0 else DARK_SQ
                lbl = tk.Label(self.board_frame, text="", bg=bg_color, fg="black",
                               font=FONT_BOARD, width=2, height=1)
                lbl.grid(row=gui_r, column=c)
                self.squares[r][c] = lbl
                
        # File Labels (A-F) under the board
        self.file_frame = tk.Frame(self.left_panel, bg=BG_COLOR)
        self.file_frame.pack(fill=tk.X, pady=(5, 0))
        for i, f in enumerate(['A', 'B', 'C', 'D', 'E', 'F']):
            tk.Label(self.file_frame, text=f, bg=BG_COLOR, fg=FG_COLOR, font=("Helvetica", 12, "bold"), width=5).grid(row=0, column=i)

        # Navigation Controls
        self.controls_frame = tk.Frame(self.left_panel, bg=BG_COLOR)
        self.controls_frame.pack(pady=20)
        
        self.btn_prev = tk.Button(self.controls_frame, text="< Prev Move", font=("Helvetica", 12), command=self.prev_move, width=12)
        self.btn_prev.grid(row=0, column=0, padx=10)
        
        self.btn_next = tk.Button(self.controls_frame, text="Next Move >", font=("Helvetica", 12), command=self.next_move, width=12)
        self.btn_next.grid(row=0, column=1, padx=10)
        
        self.btn_stop = tk.Button(self.controls_frame, text="Stop / Quit", font=("Helvetica", 12), command=self.root.destroy, width=12, bg="#d9534f", fg="white")
        self.btn_stop.grid(row=0, column=2, padx=10)

        # --- Right Panel (Analysis Telemetry) ---
        self.right_panel = tk.Frame(self.main_frame, bg="#23272A", bd=2, relief=tk.SUNKEN)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(30, 0))
        
        title_lbl = tk.Label(self.right_panel, text="Engine Telemetry", bg="#23272A", fg="#7289DA", font=("Helvetica", 16, "bold"))
        title_lbl.pack(pady=(10, 5))
        
        # Text widget for analysis stats
        self.info_text = tk.Text(self.right_panel, bg="#23272A", fg=FG_COLOR, font=FONT_INFO, wrap=tk.WORD, state=tk.DISABLED, bd=0)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

    def update_display(self):
        if not self.moves: return
        
        move_data = self.moves[self.current_idx]
        board_state = move_data["board_state"]
        
        # Update 6x6 Board Visuals
        for r in range(6):
            for c in range(6):
                piece = board_state[r][c]
                symbol = PIECE_SYMBOLS.get(piece, "")
                # Adjust text color for contrast if needed, though black unicode on standard wood colors looks best
                self.squares[r][c].config(text=symbol)

        # Formatting Eval to standard centipawns (+1.25 instead of 125)
        eval_score = move_data["eval"] / 100.0 
        eval_str = f"+{eval_score:.2f}" if eval_score > 0 else f"{eval_score:.2f}"

        # Build Analysis String
        analysis = f"Game ID:      {self.game_data.get('game_id', 'N/A')}\n"
        analysis += f"Result:       {self.game_data.get('final_result', 'Ongoing')}\n"
        analysis += "-" * 30 + "\n\n"
        
        analysis += f"Ply / Move:   {self.current_idx + 1} / {move_data['move_num']} {move_data['side']}\n"
        analysis += f"Move Played:  {move_data['move']}\n"
        analysis += "-" * 30 + "\n\n"
        
        analysis += f"Evaluation:   {eval_str}\n"
        analysis += f"Depth:        {move_data['depth']}\n"
        analysis += f"Time Spent:   {move_data['time_spent']:.3f} s\n"
        analysis += f"Nodes:        {move_data['nodes']:,}\n"
        analysis += f"Speed (NPS):  {move_data['nps']:,}\n"
        analysis += f"TT Cutoffs:   {move_data['alpha_beta_cutoffs']:,}\n\n"
        
        analysis += "Principal Variation (PV):\n"
        # Split PV to look nice
        pv_raw = move_data.get('principal_variation', 'N/A')
        pv_clean = pv_raw.replace(", ", "\n  ↳ ")
        analysis += f"  ↳ {pv_clean}\n"

        # Update Text Box safely
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, analysis)
        self.info_text.config(state=tk.DISABLED)
        
        # Update Button States
        self.btn_prev.config(state=tk.NORMAL if self.current_idx > 0 else tk.DISABLED)
        self.btn_next.config(state=tk.NORMAL if self.current_idx < len(self.moves) - 1 else tk.DISABLED)

    def next_move(self):
        if self.current_idx < len(self.moves) - 1:
            self.current_idx += 1
            self.update_display()

    def prev_move(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.update_display()

if __name__ == "__main__":
    # Ensure this matches the name of your saved JSON file
    json_filename = "Logs_robogambit/7th March/logs_5/game_1_20260310_002614.json" 
    
    root = tk.Tk()
    app = ChessVisualizer(root, json_filename)
    
    # You can also use Left/Right arrow keys to navigate!
    root.bind('<Right>', lambda event: app.next_move())
    root.bind('<Left>', lambda event: app.prev_move())
    
    root.mainloop()