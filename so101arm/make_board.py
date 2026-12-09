"""生成两张 A4 标定板：ChArUco（相机标定）+ ArUco grid（桌面平面标定）。

按 300 DPI 精确物理尺寸绘制，A4 画布居中，四周留白。

用法：
    python -m so101arm.make_board

输出：
    runs/calib/board_charuco_A4.png   5x7 方格，方格 30mm，标记 22mm，DICT_5X5_100
    runs/calib/board_grid_A4.png      5x6 标记，标记 27mm，间隔 5mm，DICT_6X6_50

打印：
    选「实际大小 / 100%」或「无缩放」，不要「适应页面」。
    打印后量：ChArUco 方格边长应 = 30mm；Grid 标记边长应 = 27mm。
    若量出来偏大偏小，按比例调打印缩放（例如量出 29mm → 缩放 300/29*30%）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from cv2 import aruco

OUT_DIR = Path("runs/calib")
DPI = 300
A4_MM = (210.0, 297.0)

# ChArUco：与 table_plane.py 的默认参数一致
CH_SQUARES = (5, 7)
CH_SQUARE_MM = 30.0
CH_MARKER_MM = 22.0
CH_DICT = aruco.DICT_5X5_100

# ArUco grid：与 runs/calib/board.json 一致
GR_MARKERS = (5, 6)
GR_MARKER_MM = 27.0
GR_SEP_MM = 5.0
GR_DICT = aruco.DICT_6X6_50


def _px(mm: float) -> int:
    return int(round(mm * DPI / 25.4))


def _a4_canvas() -> np.ndarray:
    return np.full((_px(A4_MM[1]), _px(A4_MM[0])), 255, np.uint8)


def _paste_centered(canvas: np.ndarray, img: np.ndarray) -> tuple[int, int]:
    h, w = img.shape[:2]
    ch, cw = canvas.shape[:2]
    if w > cw or h > ch:
        raise SystemExit(f"板子 {w}x{h}px 超过 A4 画布 {cw}x{ch}px")
    x0, y0 = (cw - w) // 2, (ch - h) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return x0, y0


def make_charuco() -> tuple[Path, tuple[float, float]]:
    d = aruco.getPredefinedDictionary(CH_DICT)
    board = aruco.CharucoBoard((CH_SQUARES[0], CH_SQUARES[1]),
                               CH_SQUARE_MM / 1000.0, CH_MARKER_MM / 1000.0, d)
    w_mm = CH_SQUARES[0] * CH_SQUARE_MM
    h_mm = CH_SQUARES[1] * CH_SQUARE_MM
    img = board.generateImage((_px(w_mm), _px(h_mm)), marginSize=0, borderBits=1)
    canvas = _a4_canvas()
    x0, y0 = _paste_centered(canvas, img)
    p = OUT_DIR / "board_charuco_A4.png"
    cv2.imwrite(str(p), canvas)
    print(f"  ChArUco: {w_mm:.0f}x{h_mm:.0f}mm，画布内偏移 ({x0},{y0})px")
    return p, (w_mm, h_mm)


def make_grid() -> tuple[Path, tuple[float, float]]:
    d = aruco.getPredefinedDictionary(GR_DICT)
    board = aruco.GridBoard((GR_MARKERS[0], GR_MARKERS[1]),
                            GR_MARKER_MM / 1000.0, GR_SEP_MM / 1000.0, d)
    w_mm = GR_MARKERS[0] * GR_MARKER_MM + (GR_MARKERS[0] - 1) * GR_SEP_MM
    h_mm = GR_MARKERS[1] * GR_MARKER_MM + (GR_MARKERS[1] - 1) * GR_SEP_MM
    img = board.generateImage((_px(w_mm), _px(h_mm)), marginSize=0, borderBits=1)
    canvas = _a4_canvas()
    x0, y0 = _paste_centered(canvas, img)
    p = OUT_DIR / "board_grid_A4.png"
    cv2.imwrite(str(p), canvas)
    print(f"  Grid   : {w_mm:.0f}x{h_mm:.0f}mm，画布内偏移 ({x0},{y0})px")
    return p, (w_mm, h_mm)


def main(argv=None) -> int:
    global OUT_DIR
    ap = argparse.ArgumentParser(prog="so101arm.make_board")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"生成 A4 标定板（{DPI} DPI，A4 = {_px(A4_MM[0])}x{_px(A4_MM[1])}px）")
    p1, s1 = make_charuco()
    p2, s2 = make_grid()
    print(f"\n  已存：{p1}  ({s1[0]:.0f}x{s1[1]:.0f}mm)")
    print(f"  已存：{p2}  ({s2[0]:.0f}x{s2[1]:.0f}mm)")
    print("\n打印：选「实际大小 / 100%」，不要「适应页面」。")
    print(f"  打印后量：ChArUco 方格边长 = {CH_SQUARE_MM:.0f}mm，"
          f"Grid 标记边长 = {GR_MARKER_MM:.0f}mm。")
    print("  若量出来偏大偏小，按比例调打印缩放。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
