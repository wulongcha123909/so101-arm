"""相机 → 机械臂 的板坐标修正（固定值，写死在代码里）。

为什么要有这一步
----------------
`table_plane.pixel_to_plane` 把像素换算成板坐标，但那套标定和机械臂用的板坐标
之间差了 30mm（实测：机械臂停在点击位置沿板 X 正方向 30mm 处）。

这个修正对 `look`（自动抓取）和 `teleop`（手动点击）**必须一致**，
所以只在这里定义一次：

    X_cmd = X_cam + DX
    Y_cmd = Y_cam + DY

调参过程（2026-11-27，`--offset` 四组对比）：
    (-30,0) 偏得更远    (30,0) 精确命中   ← 采用
    (0,-30) / (0,30)   都不对
"""

from __future__ import annotations

DX = 30.0     # 板 X 方向修正（mm）
DY = 0.0      # 板 Y 方向修正（mm）


def apply_board_fix(x: float, y: float) -> tuple[float, float]:
    """把相机算出来的板坐标修正到机械臂的板坐标。"""
    return float(x) + DX, float(y) + DY


def describe() -> str:
    return f"固定 dx={DX:+.1f} dy={DY:+.1f}"
