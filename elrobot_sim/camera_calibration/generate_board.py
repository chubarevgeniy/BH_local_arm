"""Generate calibration boards (ChArUco & Classic Chessboard) sized for a tablet screen."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 5
DEFAULT_DICT = cv2.aruco.DICT_4X4_50
DEFAULT_MARKER_RATIO = 0.72


def make_charuco_board(
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_length_m: float = 0.030,
    marker_ratio: float = DEFAULT_MARKER_RATIO,
    dict_id: int = DEFAULT_DICT,
) -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.Dictionary]:
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y),
        square_length_m,
        square_length_m * marker_ratio,
        aruco_dict,
    )
    return board, aruco_dict


def generate_charuco_image(
    out_path: Path,
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_px: int = 280,
    margin_px: int = 160,
    footer_px: int = 120,
) -> Path:
    board, _ = make_charuco_board(squares_x, squares_y)
    board_w = squares_x * square_px
    board_h = squares_y * square_px
    board_img = board.generateImage((board_w, board_h), marginSize=0, borderBits=1)

    total_w = board_w + 2 * margin_px
    total_h = board_h + 2 * margin_px + footer_px
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
    canvas[margin_px : margin_px + board_h, margin_px : margin_px + board_w] = cv2.cvtColor(
        board_img, cv2.COLOR_GRAY2BGR
    )

    # Draw subtle measurement guide ticks under the board (not touching the board quiet zone!)
    y_line = margin_px + board_h + 45
    x0 = margin_px
    x1 = margin_px + board_w
    cv2.line(canvas, (x0, y_line), (x1, y_line), (80, 80, 80), 3)
    cv2.line(canvas, (x0, y_line - 15), (x0, y_line + 15), (80, 80, 80), 3)
    cv2.line(canvas, (x1, y_line - 15), (x1, y_line + 15), (80, 80, 80), 3)

    label = (
        f"ChArUco {squares_x}x{squares_y} ({squares_x - 1}x{squares_y - 1} inner corners, DICT_4X4_50)  |  "
        f"Measure full width ({squares_x} squares) in mm and divide by {squares_x}"
    )
    cv2.putText(
        canvas,
        label,
        (x0, y_line + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (50, 50, 50),
        2,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def generate_chessboard_image(
    out_path: Path,
    squares_x: int = 8,
    squares_y: int = 6,
    square_px: int = 260,
    margin_px: int = 160,
    footer_px: int = 120,
) -> Path:
    board_w = squares_x * square_px
    board_h = squares_y * square_px
    total_w = board_w + 2 * margin_px
    total_h = board_h + 2 * margin_px + footer_px
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

    for r in range(squares_y):
        for c in range(squares_x):
            if (r + c) % 2 == 0:
                y0 = margin_px + r * square_px
                x0 = margin_px + c * square_px
                canvas[y0 : y0 + square_px, x0 : x0 + square_px] = (0, 0, 0)

    y_line = margin_px + board_h + 45
    x0 = margin_px
    x1 = margin_px + board_w
    cv2.line(canvas, (x0, y_line), (x1, y_line), (80, 80, 80), 3)
    cv2.line(canvas, (x0, y_line - 15), (x0, y_line + 15), (80, 80, 80), 3)
    cv2.line(canvas, (x1, y_line - 15), (x1, y_line + 15), (80, 80, 80), 3)
    label = (
        f"Chessboard {squares_x}x{squares_y} ({squares_x - 1}x{squares_y - 1} inner corners)  |  "
        f"Measure full width ({squares_x} squares) in mm and divide by {squares_x}"
    )
    cv2.putText(canvas, label, (x0, y_line + 52), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (50, 50, 50), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate calibration boards for a tablet screen.")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "boards")
    args = p.parse_args()
    p1 = generate_charuco_image(args.out_dir / "charuco_7x5.png")
    p2 = generate_chessboard_image(args.out_dir / "chessboard_8x6.png")
    print(f"Generated ChArUco board:    {p1}")
    print(f"Generated Chessboard:       {p2}")


if __name__ == "__main__":
    main()
