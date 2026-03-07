"""
Headless test script for perception.py
Runs the pipeline on all board images and prints detected board states.
Does not open any GUI windows.
"""
import sys
import os
import cv2
import numpy as np

# Monkey-patch cv2.imshow and cv2.waitKey to suppress GUI
cv2.imshow = lambda *args, **kwargs: None
cv2.waitKey = lambda *args, **kwargs: 0
cv2.destroyAllWindows = lambda *args, **kwargs: None

# Add the task directory to the path
task_dir = "/home/arnav-panjla/Desktop/Codes/ToDo/serious_todo/robo_gambit/Task2-Perception"
sys.path.insert(0, task_dir)

from perception import RoboGambit_Perception

def test_all_boards():
    input_dir = os.path.join(task_dir, "input")
    image_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.png')])
    
    print("=" * 60)
    print("PERCEPTION PIPELINE TEST - ALL BOARD IMAGES")
    print("=" * 60)
    
    for img_file in image_files:
        img_path = os.path.join(input_dir, img_file)
        image = cv2.imread(img_path)
        if image is None:
            print(f"\nFailed to load: {img_file}")
            continue
            
        print(f"\n{'='*60}")
        print(f"Processing: {img_file}")
        print(f"Image size: {image.shape}")
        print(f"{'='*60}")
        
        perception = RoboGambit_Perception()
        
        # Run the pipeline
        perception.process_image(image)
        
        print(f"\nBoard state:")
        print(perception.board)
        
        # Print non-zero entries
        non_zero = np.argwhere(perception.board != 0)
        print(f"\nDetected pieces ({len(non_zero)}):")
        for pos in non_zero:
            r, c = pos
            piece_id = perception.board[r][c]
            print(f"  Piece {piece_id} at row={r}, col={c}")
        
        # Print the corner pixels and homography for debugging
        print(f"\nCorner pixels detected: {perception.corner_pixels}")
        if perception.H_matrix is not None:
            print(f"Homography matrix:\n{perception.H_matrix}")
            
            # Verify by transforming corner markers back
            print(f"\nHomography verification (corner markers):")
            for mid, (wx, wy) in perception.corner_world.items():
                if mid in perception.corner_pixels:
                    px, py = perception.corner_pixels[mid]
                    tw_x, tw_y = perception.pixel_to_world(px, py)
                    err = np.sqrt((tw_x - wx)**2 + (tw_y - wy)**2)
                    print(f"  Marker {mid}: pixel=({px:.1f},{py:.1f}) -> world=({tw_x:.1f},{tw_y:.1f}) expected=({wx},{wy}) error={err:.2f}")
        
        print()

def test_coordinate_mapping():
    """Test the place_piece_on_board coordinate mapping logic"""
    print("\n" + "="*60)
    print("COORDINATE MAPPING TEST")
    print("="*60)
    
    perception = RoboGambit_Perception()
    
    # Test known world coordinates that should map to specific cells
    test_cases = [
        # (world_x, world_y, expected_row, expected_col, description)
        (250, 250, 0, 0, "Top-left cell center"),
        (150, 250, 0, 1, "Row 0, Col 1"),
        (50, 250, 0, 2, "Row 0, Col 2"),
        (-50, 250, 0, 3, "Row 0, Col 3"),
        (-150, 250, 0, 4, "Row 0, Col 4"),
        (-250, 250, 0, 5, "Row 0, Col 5"),
        (250, 150, 1, 0, "Row 1, Col 0"),
        (250, -250, 5, 0, "Row 5, Col 0"),
        (-250, -250, 5, 5, "Row 5, Col 5"),
        # Edge cases / boundary tests
        (300, 300, 0, 0, "Board origin"),
        (-300, -300, 5, 5, "Board opposite corner (just within -300 boundary)"),
    ]
    
    all_passed = True
    for wx, wy, exp_row, exp_col, desc in test_cases:
        perception.board[:] = 0
        perception.place_piece_on_board(1, wx, wy)
        
        placed = np.argwhere(perception.board != 0)
        if len(placed) == 1:
            r, c = placed[0]
            status = "PASS" if (r == exp_row and c == exp_col) else "FAIL"
            if status == "FAIL":
                all_passed = False
            print(f"  [{status}] {desc}: world=({wx},{wy}) -> ({r},{c}), expected=({exp_row},{exp_col})")
        elif len(placed) == 0:
            print(f"  [FAIL] {desc}: world=({wx},{wy}) -> NOT PLACED, expected=({exp_row},{exp_col})")
            all_passed = False
        else:
            print(f"  [FAIL] {desc}: world=({wx},{wy}) -> MULTIPLE PLACED, expected=({exp_row},{exp_col})")
            all_passed = False
    
    print(f"\nCoordinate mapping: {'ALL PASSED' if all_passed else 'SOME FAILED'}")

if __name__ == "__main__":
    test_coordinate_mapping()
    test_all_boards()
