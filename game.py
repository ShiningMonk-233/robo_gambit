import numpy as np
import ctypes
import os
import platform
from typing import Optional

# --- 1. Auto-Compile & Load C++ Engine ---
system = platform.system()
lib_ext = ".dll" if system == "Windows" else ".so"
lib_path = os.path.abspath(f"./engine{lib_ext}")
cpp_path = os.path.abspath("./engine.cpp")

if not os.path.exists(lib_path):
    print(f"[game.py] Compiling C++ engine for {system}...")
    
    # Enforce C++17 standard to fix Mac 'constexpr' and 'auto' errors
    if system == "Darwin":  # macOS (Your MacBook)
        compile_cmd = f"g++ -std=c++17 -O3 -shared -fPIC {cpp_path} -o {lib_path}"
    elif system == "Windows":
        compile_cmd = f"g++ -std=c++17 -O3 -shared -fPIC {cpp_path} -o {lib_path}"
    else:  # Linux (The Jetson Orin)
        compile_cmd = f"g++ -std=c++17 -O3 -march=native -ffast-math -shared -fPIC {cpp_path} -o {lib_path}"
        
    os.system(compile_cmd)

# Load the compiled shared object library into memory
try:
    engine_lib = ctypes.CDLL(lib_path)
    # Match the C++ signature
    engine_lib.search_best_move.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_bool, ctypes.c_int]
    engine_lib.search_best_move.restype = ctypes.c_char_p
except Exception as e:
    print(f"CRITICAL ERROR: Failed to load C++ engine: {e}")
    engine_lib = None

# --- 2. Python State Tracking ---
GAME_HISTORY = {}

def get_board_hash_simple(board: np.ndarray) -> int:
    """A quick byte-hash to track game length in Python."""
    return hash(board.tobytes())

# --- 3. The Official Submission Function ---
def get_best_move(board: np.ndarray, playing_white: bool = True) -> Optional[str]:
    """
    RoboGambit Task 1 Entry.
    Acts as a high-speed bridge between the judges' Python runner and our C++ Bitboard engine.
    """
    if engine_lib is None:
        print("Error: C++ Engine not loaded.")
        return None

    # Track ply count to pass down for Time-Banking logic
    h = get_board_hash_simple(board)
    GAME_HISTORY[h] = GAME_HISTORY.get(h, 0) + 1
    current_ply = sum(GAME_HISTORY.values())

    # Flatten the 2D numpy array into a 1D contiguous C-array (36 integers)
    flat_board = board.flatten().astype(np.int32)
    c_board = flat_board.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    # Call the C++ engine! (Execution blocks here while C++ searches)
    move_bytes = engine_lib.search_best_move(c_board, playing_white, current_ply)

    if move_bytes:
        # Decode the C-string back to a standard Python string
        move_str = move_bytes.decode('utf-8')
        if move_str == "NONE":
            return None
        return move_str
    
    return None

# --- 4. Sandbox Tester ---
if __name__ == "__main__":
    print("Testing RoboGambit Python -> C++ Bridge...")
    # The standard 6x6 starting position
    initial_board = np.array([
        [ 2,  3,  4,  5,  3,  2],
        [ 1,  1,  1,  1,  1,  1],
        [ 0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0],
        [ 6,  6,  6,  6,  6,  6],
        [ 7,  8,  9, 10,  8,  7],
    ], dtype=np.int32)
    
    best_move = get_best_move(initial_board, playing_white=True)
    print(f"C++ Engine returned: {best_move}")