"""
Seed batch 10 / 10  —  boards 451–500
Run on PC #10:  python batch_10.py

50 boards x 2 colour sides = 100 games.
Prints an Elo decision at the end.
"""

import numpy as np
import time
import math
import json
import os
from datetime import datetime

import new      as base
import newspeed as test


# == Elo evaluator ===========================================================
def evaluate_patch(wins, losses, draws, baseline_elo=1200.0):
    total = wins + losses + draws
    if total == 0:
        return baseline_elo
    score = wins + draws * 0.5
    wp    = score / total
    if wp == 1.0:
        diff = 400.0
    elif wp == 0.0:
        diff = -400.0
    else:
        diff = -400 * math.log10(1 / wp - 1)
    elo = baseline_elo + diff

    if wp < 0.5:   status, action = "Regression",         "REJECT: Revert the patch."
    elif wp < 0.6: status, action = "Inconclusive",       "TRASH: No significant improvement."
    elif wp < 0.7: status, action = "Slight Improvement", "VERIFY: Run 20 more games."
    elif wp < 0.8: status, action = "Likely Stronger",    "MERGE: Solid improvement."
    else:          status, action = "Massive Success",     "MERGE IMMEDIATELY."

    print("\n" + "="*55)
    print(f"  RESULTS:      {wins}W  {losses}L  {draws}D")
    print(f"  WIN RATE:     {wp*100:.1f}%")
    print(f"  BASELINE ELO: {baseline_elo:.1f}")
    print(f"  TEST ELO:     {elo:.1f}  ({diff:+.1f})")
    print(f"  STATUS:       {status}")
    print(f"  ACTION:       {action}")
    print("="*55)
    return elo


# == Move helpers ============================================================
def parse_and_apply_move(board, move_str):
    piece_str, coords = move_str.split(":")
    promo = None
    if "=" in coords:
        coords, ps = coords.split("=")
        promo = int(ps)
    src_s, dst_s = coords.split("->")
    col_map = {"A":0,"B":1,"C":2,"D":3,"E":4,"F":5}
    sc, sr  = col_map[src_s[0].upper()], int(src_s[1]) - 1
    dc, dr  = col_map[dst_s[0].upper()], int(dst_s[1]) - 1
    nb      = board.copy()
    nb[sr][sc] = 0
    nb[dr][dc] = promo if promo is not None else int(piece_str)
    return nb


# == Game loop ===============================================================
def play_game(white_engine, black_engine, starting_board, game_id, max_moves=100):
    for eng in (white_engine, black_engine):
        if hasattr(eng, "reset_game"):
            eng.reset_game()
        elif hasattr(eng, "GAME_HISTORY"):
            eng.GAME_HISTORY.clear()

    board   = starting_board.copy()
    history = []

    for move_num in range(max_moves):
        w_move = white_engine.get_best_move(board, playing_white=True)
        if w_move is None:
            result = "B" if white_engine.is_in_check(board, True) else "D"
            _save(game_id, history, result)
            return result
        ws = white_engine.STATS
        history.append({
            "move_num": move_num+1, "side": "White", "move": w_move,
            "board_state": board.tolist(),
            "eval": ws.get("eval_score",0), "depth": ws.get("depth_reached",0),
            "nodes": ws.get("nodes",0),     "nps":   ws.get("nps",0),
            "time_spent": ws.get("time_spent",0),
            "alpha_beta_cutoffs": ws.get("cutoffs",0),
            "principal_variation": ws.get("pv",""),
        })
        board = parse_and_apply_move(board, w_move)

        b_move = black_engine.get_best_move(board, playing_white=False)
        if b_move is None:
            result = "W" if black_engine.is_in_check(board, False) else "D"
            _save(game_id, history, result)
            return result
        bs = black_engine.STATS
        history.append({
            "move_num": move_num+1, "side": "Black", "move": b_move,
            "board_state": board.tolist(),
            "eval": bs.get("eval_score",0), "depth": bs.get("depth_reached",0),
            "nodes": bs.get("nodes",0),     "nps":   bs.get("nps",0),
            "time_spent": bs.get("time_spent",0),
            "alpha_beta_cutoffs": bs.get("cutoffs",0),
            "principal_variation": bs.get("pv",""),
        })
        board = parse_and_apply_move(board, b_move)

    _save(game_id, history, "D")
    return "D"


def _save(game_id, history, result):
    os.makedirs("logs", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fn = f"logs/game_{game_id}_{ts}.json"
    with open(fn, "w") as f:
        json.dump({"game_id":game_id,"final_result":result,"moves":history},
                  f, indent=4)
    print(f"    log -> {fn}")


# == Board seeds =============================================================
SEEDS = [
        [
            [5, 2, 3, 4, 2, 3],
            [1, 0, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 0, 6],
            [10, 7, 8, 9, 7, 8]
        ],
        [
            [3, 2, 4, 2, 5, 3],
            [1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 0, 6, 6],
            [8, 7, 9, 7, 10, 8]
        ],
        [
            [5, 2, 3, 3, 2, 4],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [10, 7, 8, 8, 7, 9]
        ],
        [
            [3, 2, 2, 4, 5, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 0],
            [8, 7, 7, 9, 10, 8]
        ],
        [
            [3, 5, 4, 2, 2, 3],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [8, 10, 9, 7, 7, 8]
        ],
        [
            [4, 5, 2, 3, 3, 2],
            [1, 1, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 0, 6, 6],
            [9, 10, 7, 8, 8, 7]
        ],
        [
            [2, 4, 3, 5, 2, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 9, 8, 10, 7, 8]
        ],
        [
            [4, 2, 3, 5, 2, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [9, 7, 8, 10, 7, 8]
        ],
        [
            [2, 3, 3, 4, 2, 5],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 8, 8, 9, 7, 10]
        ],
        [
            [3, 2, 4, 2, 5, 3],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [8, 7, 9, 7, 10, 8]
        ],
        [
            [2, 3, 3, 2, 4, 5],
            [1, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 0, 6, 6, 6, 6],
            [7, 8, 8, 7, 9, 10]
        ],
        [
            [2, 3, 5, 2, 3, 4],
            [1, 1, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 6, 6, 6, 6, 6],
            [7, 8, 10, 7, 8, 9]
        ],
        [
            [3, 5, 2, 4, 2, 3],
            [1, 1, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 0, 6],
            [8, 10, 7, 9, 7, 8]
        ],
        [
            [4, 2, 3, 3, 2, 5],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [9, 7, 8, 8, 7, 10]
        ],
        [
            [3, 3, 2, 5, 2, 4],
            [1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 0, 6, 6],
            [8, 8, 7, 10, 7, 9]
        ],
        [
            [3, 5, 2, 2, 4, 3],
            [1, 0, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 0, 6],
            [8, 10, 7, 7, 9, 8]
        ],
        [
            [3, 5, 2, 2, 4, 3],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [8, 10, 7, 7, 9, 8]
        ],
        [
            [2, 3, 5, 2, 3, 4],
            [1, 1, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 6, 6, 6, 6, 6],
            [7, 8, 10, 7, 8, 9]
        ],
        [
            [2, 2, 5, 4, 3, 3],
            [1, 1, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 6, 6],
            [7, 7, 10, 9, 8, 8]
        ],
        [
            [2, 4, 3, 3, 5, 2],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 9, 8, 8, 10, 7]
        ],
        [
            [3, 4, 2, 2, 5, 3],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [8, 9, 7, 7, 10, 8]
        ],
        [
            [3, 2, 2, 5, 4, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 0],
            [8, 7, 7, 10, 9, 8]
        ],
        [
            [2, 3, 4, 2, 3, 5],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 8, 9, 7, 8, 10]
        ],
        [
            [4, 5, 2, 3, 3, 2],
            [1, 1, 1, 1, 0, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 6, 6],
            [9, 10, 7, 8, 8, 7]
        ],
        [
            [2, 4, 3, 3, 5, 2],
            [1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 0, 6, 6],
            [7, 9, 8, 8, 10, 7]
        ],
        [
            [2, 3, 2, 5, 3, 4],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 0],
            [7, 8, 7, 10, 8, 9]
        ],
        [
            [3, 2, 5, 3, 2, 4],
            [1, 0, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 0, 6],
            [8, 7, 10, 8, 7, 9]
        ],
        [
            [3, 4, 5, 2, 2, 3],
            [1, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 0, 6],
            [8, 9, 10, 7, 7, 8]
        ],
        [
            [3, 2, 5, 2, 4, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 0],
            [8, 7, 10, 7, 9, 8]
        ],
        [
            [4, 3, 5, 2, 3, 2],
            [1, 1, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 0, 6, 6, 6, 6],
            [9, 8, 10, 7, 8, 7]
        ],
        [
            [2, 5, 4, 2, 3, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 10, 9, 7, 8, 8]
        ],
        [
            [2, 3, 5, 2, 3, 4],
            [1, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 0, 6, 6],
            [7, 8, 10, 7, 8, 9]
        ],
        [
            [2, 4, 5, 2, 3, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 9, 10, 7, 8, 8]
        ],
        [
            [4, 2, 3, 3, 2, 5],
            [1, 1, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 6, 6, 6, 6, 6],
            [9, 7, 8, 8, 7, 10]
        ],
        [
            [4, 2, 5, 3, 3, 2],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [9, 7, 10, 8, 8, 7]
        ],
        [
            [3, 4, 5, 3, 2, 2],
            [1, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 0, 6, 6],
            [8, 9, 10, 8, 7, 7]
        ],
        [
            [2, 3, 3, 5, 4, 2],
            [1, 1, 1, 1, 0, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 6, 6],
            [7, 8, 8, 10, 9, 7]
        ],
        [
            [3, 3, 4, 5, 2, 2],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [8, 8, 9, 10, 7, 7]
        ],
        [
            [3, 5, 4, 2, 2, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [8, 10, 9, 7, 7, 8]
        ],
        [
            [5, 4, 3, 2, 2, 3],
            [0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [10, 9, 8, 7, 7, 8]
        ],
        [
            [4, 2, 3, 3, 2, 5],
            [1, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 0, 6, 6, 6, 6],
            [9, 7, 8, 8, 7, 10]
        ],
        [
            [5, 3, 3, 2, 4, 2],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 0],
            [10, 8, 8, 7, 9, 7]
        ],
        [
            [3, 3, 2, 4, 2, 5],
            [1, 0, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 0, 6],
            [8, 8, 7, 9, 7, 10]
        ],
        [
            [3, 2, 5, 3, 4, 2],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 0],
            [8, 7, 10, 8, 9, 7]
        ],
        [
            [2, 5, 3, 4, 2, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 10, 8, 9, 7, 8]
        ],
        [
            [4, 3, 3, 5, 2, 2],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 0],
            [9, 8, 8, 10, 7, 7]
        ],
        [
            [2, 2, 5, 3, 3, 4],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [7, 7, 10, 8, 8, 9]
        ],
        [
            [5, 4, 3, 2, 2, 3],
            [1, 0, 1, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 6, 0, 6],
            [10, 9, 8, 7, 7, 8]
        ],
        [
            [4, 2, 3, 3, 2, 5],
            [1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 0, 0, 6, 6],
            [9, 7, 8, 8, 7, 10]
        ],
        [
            [3, 2, 4, 2, 5, 3],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 6, 6, 6, 6, 6],
            [8, 7, 9, 7, 10, 8]
        ]
    ]


# == Tournament ==============================================================
if __name__ == "__main__":
    wins = losses = draws = 0
    print(f"Batch 10 — 50 boards x 2 colour sides = 100 games")
    t0 = time.time()

    for i, raw in enumerate(SEEDS):
        board = np.array(raw, dtype=int)
        gid   = 901 + i * 2
        print(f"\n--- Board {i+1:02d}/50 ---")

        res_a = play_game(test, base, board, gid)
        if   res_a == "W": wins   += 1; print("  Game A (Test=White):  TEST WINS")
        elif res_a == "B": losses += 1; print("  Game A (Test=White):  BASELINE WINS")
        else:              draws  += 1; print("  Game A (Test=White):  DRAW")

        res_b = play_game(base, test, board, gid+1)
        if   res_b == "B": wins   += 1; print("  Game B (Test=Black):  TEST WINS")
        elif res_b == "W": losses += 1; print("  Game B (Test=Black):  BASELINE WINS")
        else:              draws  += 1; print("  Game B (Test=Black):  DRAW")

    print(f"\nBatch done in {time.time()-t0:.1f}s")
    evaluate_patch(wins, losses, draws)
