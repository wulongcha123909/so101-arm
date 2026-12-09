"""so101arm —— SO-101 的原子动作与遥操作（独立项目）。

  kinematics.py  正逆解 + 标定模型（从 so101-evolve 原样保留）
  table_plane.py 桌面坐标标定：像素 ↔ 板坐标（原样保留）
  camera.py      相机抓帧（原样保留）
  hardware.py    硬件层：连接 / 读状态 / 下发（带限位）
  atoms.py       原子动作：move_xyz / wrist / roll / gripper / home
  teleop.py      实时画面 + 键盘鼠标操作
  selftest.py    不连硬件跑一遍
"""

from .atoms import Atoms, ease

__all__ = ["Atoms", "ease"]
