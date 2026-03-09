"""
generate_seeds.py  (500-board edition)
======================================
Generates 500 unique 6x6 board positions split across 10 batch files,
50 boards each — one file per PC.

Each batch plays 50 boards x 2 colour sides = 100 games.
Grand total across all 10 PCs: 500 unique positions, 1000 games.

Pool breakdown (500 total, zero duplicates):
  Pool A — 72  strict Fischer-random (King inner, Bishops opposite colour)
  Pool B — 36  relaxed Fischer-random (King on edge cols 0/5)
  Pool C — 200 pawn-offset variants   (back ranks x 4 pawn structures, capped)
  Pool D — 192 opening-book 2-ply     (back rank + one pawn push each side)

Piece legend:
  Black: 2=Knight  3=Bishop  4=Queen  5=King  1=Pawn
  White: 7=Knight  8=Bishop  9=Queen  10=King 6=Pawn  0=Empty
"""

import itertools, random, os

# ---------------------------------------------------------------------------
# Piece codes
# ---------------------------------------------------------------------------
BK,BQ,BB,BN,BP = 5,4,3,2,1
WK,WQ,WB,WN,WP = 10,9,8,7,6
EM = 0
COLS = 6

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def mirror(rank):
    m = {BK:WK, BQ:WQ, BB:WB, BN:WN}
    return [m[p] for p in rank]

def all_back_ranks(king_cols=None):
    if king_cols is None:
        king_cols = range(COLS)
    seen, out = set(), []
    for kc in king_cols:
        others = [c for c in range(COLS) if c != kc]
        for bc1,bc2 in itertools.combinations(others, 2):
            if (bc1+bc2) % 2 == 0:
                continue
            leftover = [c for c in others if c not in (bc1,bc2)]
            for qi,qc in enumerate(leftover):
                nc1,nc2 = [leftover[j] for j in range(3) if j != qi]
                rank = [EM]*COLS
                rank[kc]=BK; rank[bc1]=BB; rank[bc2]=BB
                rank[qc]=BQ; rank[nc1]=BN; rank[nc2]=BN
                key = tuple(rank)
                if key not in seen:
                    seen.add(key)
                    out.append(rank)
    return out

def make_board(back_rank, mid=None):
    if mid is None:
        bp_row, wp_row = [BP]*COLS, [WP]*COLS
    else:
        bp_row, wp_row = mid
    return [
        list(back_rank),
        list(bp_row),
        [EM]*COLS,
        [EM]*COLS,
        list(wp_row),
        mirror(list(back_rank)),
    ]

# ---------------------------------------------------------------------------
# Pool A — 72 boards
# ---------------------------------------------------------------------------
def build_pool_a():
    return [make_board(r) for r in all_back_ranks(king_cols=range(1, COLS-1))]

# ---------------------------------------------------------------------------
# Pool B — 36 boards
# ---------------------------------------------------------------------------
def build_pool_b():
    return [make_board(r) for r in all_back_ranks(king_cols=[0, COLS-1])]

# ---------------------------------------------------------------------------
# Pool C — 200 boards (4 pawn structures x 50 back ranks)
# ---------------------------------------------------------------------------
PAWN_STRUCTURES = [
    ([EM,BP,BP,BP,BP,BP], [WP,WP,WP,WP,WP,WP]),   # black left flank pushed
    ([BP,BP,BP,BP,BP,BP], [WP,WP,WP,WP,WP,EM]),   # white right flank pushed
    ([BP,BP,EM,EM,BP,BP], [WP,WP,EM,EM,WP,WP]),   # centre open
    ([BP,EM,BP,EM,BP,BP], [WP,WP,EM,WP,EM,WP]),   # staggered
]

def build_pool_c(rng, cap=200):
    ranks = all_back_ranks()          # 120 total back ranks
    rng.shuffle(ranks)
    boards, seen = [], set()
    for rank in ranks:
        for bp_row, wp_row in PAWN_STRUCTURES:
            b   = make_board(rank, (bp_row, wp_row))
            key = tuple(tuple(r) for r in b)
            if key not in seen:
                seen.add(key)
                boards.append(b)
                if len(boards) == cap:
                    return boards
    return boards

# ---------------------------------------------------------------------------
# Pool D — 192 boards (opening book 2-ply)
# ---------------------------------------------------------------------------
OPENING_PAIRS = [
    (0,5),(1,4),(2,3),(0,2),(5,3),
    (1,1),(3,0),(4,4),(2,5),(3,3),
    (0,0),(5,5),(1,3),(4,2),(2,4),
    (3,1),(0,3),(5,2),(1,5),(4,1),
]

def push(pawn_row, col):
    row = list(pawn_row)
    row[col] = EM
    return row

def build_pool_d(rng, existing_keys, cap=192):
    ranks = all_back_ranks()
    rng.shuffle(ranks)
    boards = []
    for rank in ranks:
        for wc, bc in OPENING_PAIRS:
            bp_row = push([BP]*COLS, bc)
            wp_row = push([WP]*COLS, wc)
            b   = make_board(rank, (bp_row, wp_row))
            key = tuple(tuple(r) for r in b)
            if key not in existing_keys:
                existing_keys.add(key)
                boards.append(b)
                if len(boards) == cap:
                    return boards
    return boards

# ---------------------------------------------------------------------------
# Assemble 500 unique boards
# ---------------------------------------------------------------------------
def generate_500(seed=42):
    rng = random.Random(seed)

    pa = build_pool_a()                      # 72
    pb = build_pool_b()                      # 36
    pc = build_pool_c(rng, cap=200)          # 200

    seen = set(tuple(tuple(r) for r in b) for b in pa+pb+pc)
    pd   = build_pool_d(rng, seen, cap=192)  # 192

    all_boards = pa + pb + pc + pd           # 500

    # Final dedup check
    final_seen, unique = set(), []
    for b in all_boards:
        key = tuple(tuple(r) for r in b)
        if key not in final_seen:
            final_seen.add(key)
            unique.append(b)

    print(f"  Pool A (strict Fischer):         {len(pa):>3}")
    print(f"  Pool B (edge-king):              {len(pb):>3}")
    print(f"  Pool C (pawn offsets, capped):   {len(pc):>3}")
    print(f"  Pool D (opening-book 2-ply):     {len(pd):>3}")
    print(f"  Total before dedup:              {len(all_boards):>3}")
    print(f"  Total after  dedup:              {len(unique):>3}")

    rng.shuffle(unique)
    return unique[:500]

# ---------------------------------------------------------------------------
# Batch file template
# ---------------------------------------------------------------------------
BATCH_TEMPLATE = '''\
"""
Seed batch {batch_num:02d} / 10  —  boards {first}–{last}
Run on PC #{batch_num}:  python batch_{batch_num:02d}.py

{num_seeds} boards x 2 colour sides = {num_games} games.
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

    print("\\n" + "="*55)
    print(f"  RESULTS:      {{wins}}W  {{losses}}L  {{draws}}D")
    print(f"  WIN RATE:     {{wp*100:.1f}}%")
    print(f"  BASELINE ELO: {{baseline_elo:.1f}}")
    print(f"  TEST ELO:     {{elo:.1f}}  ({{diff:+.1f}})")
    print(f"  STATUS:       {{status}}")
    print(f"  ACTION:       {{action}}")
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
    col_map = {{"A":0,"B":1,"C":2,"D":3,"E":4,"F":5}}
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
        history.append({{
            "move_num": move_num+1, "side": "White", "move": w_move,
            "board_state": board.tolist(),
            "eval": ws.get("eval_score",0), "depth": ws.get("depth_reached",0),
            "nodes": ws.get("nodes",0),     "nps":   ws.get("nps",0),
            "time_spent": ws.get("time_spent",0),
            "alpha_beta_cutoffs": ws.get("cutoffs",0),
            "principal_variation": ws.get("pv",""),
        }})
        board = parse_and_apply_move(board, w_move)

        b_move = black_engine.get_best_move(board, playing_white=False)
        if b_move is None:
            result = "W" if black_engine.is_in_check(board, False) else "D"
            _save(game_id, history, result)
            return result
        bs = black_engine.STATS
        history.append({{
            "move_num": move_num+1, "side": "Black", "move": b_move,
            "board_state": board.tolist(),
            "eval": bs.get("eval_score",0), "depth": bs.get("depth_reached",0),
            "nodes": bs.get("nodes",0),     "nps":   bs.get("nps",0),
            "time_spent": bs.get("time_spent",0),
            "alpha_beta_cutoffs": bs.get("cutoffs",0),
            "principal_variation": bs.get("pv",""),
        }})
        board = parse_and_apply_move(board, b_move)

    _save(game_id, history, "D")
    return "D"


def _save(game_id, history, result):
    os.makedirs("logs", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fn = f"logs/game_{{game_id}}_{{ts}}.json"
    with open(fn, "w") as f:
        json.dump({{"game_id":game_id,"final_result":result,"moves":history}},
                  f, indent=4)
    print(f"    log -> {{fn}}")


# == Board seeds =============================================================
SEEDS = {seeds_repr}


# == Tournament ==============================================================
if __name__ == "__main__":
    wins = losses = draws = 0
    print(f"Batch {batch_num:02d} — {num_seeds} boards x 2 colour sides = {num_games} games")
    t0 = time.time()

    for i, raw in enumerate(SEEDS):
        board = np.array(raw, dtype=int)
        gid   = {first_game_id} + i * 2
        print(f"\\n--- Board {{i+1:02d}}/{num_seeds} ---")

        res_a = play_game(test, base, board, gid)
        if   res_a == "W": wins   += 1; print("  Game A (Test=White):  TEST WINS")
        elif res_a == "B": losses += 1; print("  Game A (Test=White):  BASELINE WINS")
        else:              draws  += 1; print("  Game A (Test=White):  DRAW")

        res_b = play_game(base, test, board, gid+1)
        if   res_b == "B": wins   += 1; print("  Game B (Test=Black):  TEST WINS")
        elif res_b == "W": losses += 1; print("  Game B (Test=Black):  BASELINE WINS")
        else:              draws  += 1; print("  Game B (Test=Black):  DRAW")

    print(f"\\nBatch done in {{time.time()-t0:.1f}}s")
    evaluate_patch(wins, losses, draws)
'''


def board_to_python(board):
    inner = ",\n            ".join(str(row) for row in board)
    return f"[\n            {inner}\n        ]"

def write_batch(batch_num, boards, out_dir):
    first     = (batch_num - 1) * 50 + 1
    last      = first + len(boards) - 1
    num_seeds = len(boards)
    num_games = num_seeds * 2

    seeds_parts = [f"\n        {board_to_python(b)}" for b in boards]
    seeds_repr  = "[" + ",".join(seeds_parts) + "\n    ]"

    content = BATCH_TEMPLATE.format(
        batch_num     = batch_num,
        first         = first,
        last          = last,
        num_seeds     = num_seeds,
        num_games     = num_games,
        seeds_repr    = seeds_repr,
        first_game_id = (first - 1) * 2 + 1,
    )

    path = os.path.join(out_dir, f"batch_{batch_num:02d}.py")
    with open(path, "w") as fh:
        fh.write(content)
    kb = os.path.getsize(path) // 1024
    print(f"  batch_{batch_num:02d}.py  —  {num_seeds} boards, {num_games} games  ({kb} KB)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    BATCHES = 10
    EACH    = 50
    OUT_DIR = "seeds"
    SEED    = 42   # change to reshuffle

    os.makedirs(OUT_DIR, exist_ok=True)

    print("Building 500 unique 6x6 boards from 4 pools ...\n")
    boards = generate_500(seed=SEED)

    print(f"\nWriting {BATCHES} batch files ({EACH} boards each) ...\n")
    for b in range(BATCHES):
        chunk = boards[b * EACH : (b + 1) * EACH]
        write_batch(b + 1, chunk, OUT_DIR)

    print(f"""
Done!
  10 files in ./{OUT_DIR}/
  Each file   :  50 unique boards x 2 colour sides = 100 games
  Grand total :  500 unique positions, 1000 games across all 10 PCs

Deployment — copy new.py + newspeed.py alongside each batch file:
  python batch_01.py  (PC 1)
  ...
  python batch_10.py  (PC 10)
""")
