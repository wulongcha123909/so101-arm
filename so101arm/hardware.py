"""硬件层：连接 / 读状态 / 下发（带限位）。

从 so101-evolve 的 skills.py 抽出，只保留驱动必需的部分：
  · LIMITS 与 limits_from_calibration（从 lerobot 标定文件读真实行程）
  · Arm（连接、读观测、断开）
  · Driver（唯一出口：所有关节指令都从 send() 走，统一钳制限位）
运动学在 kinematics.py，桌面标定在 table_plane.py，本文件不碰坐标系。
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

L1 = 0.1159          # 大臂长度 m
L2 = 0.1350          # 小臂长度 m
THETA1_OFFSET = math.atan2(0.028, 0.11257) # 舵机零位与连杆中心方向的错位，
THETA2_OFFSET = math.atan2(0.0052, 0.1349) + THETA1_OFFSET

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"] # 固定遍历名称顺序

# 默认限位（度）。真机上会被 Arm.connect() 用标定文件里的真实范围覆盖，这里做兜底保护
LIMITS = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-98.0, 98.0),
    "elbow_flex": (-95.0, 95.0),
    "wrist_flex": (-100.0, 100.0),
    "wrist_roll": (-180.0, 180.0),
    "gripper": (-65.0, 65.0),
}


def limits_from_calibration(robot_id: str, expand: float = 1.15,
                            margin: float = 0.0) -> dict[str, tuple[float, float]]:
    """从 lerobot 的标定文件算出每个关节的度数限位。

    lerobot 在 use_degrees=True 时的换算（motors_bus._normalize）：
        deg = (raw - mid) * 360 / 4095,  mid = (range_min + range_max) / 2
    所以每个关节的可动范围是对称的 ±(span/2)*360/4095。

    注意：range_min/max 是**标定时手动扫动记录**的（lerobot issue #3586），
    如果当时没扫满，记录范围会比真实行程小——实测就遇到过 elbow 记录 ±93.5
    但机械臂实际停在 97°。所以这里默认放大 6%（expand），再由 Arm.connect()
    用当前实测姿态进一步扩展。
    """
    import json
    from pathlib import Path

    path = (Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
            / "robots" / "so_follower" / f"{robot_id}.json")
    if not path.exists():
        return {}
    try:
        cal = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    out: dict[str, tuple[float, float]] = {}
    for name, c in cal.items():
        if not isinstance(c, dict) or "range_min" not in c:
            continue
        lo_raw, hi_raw = float(c["range_min"]), float(c["range_max"])
        if hi_raw <= lo_raw:
            continue
        span = (hi_raw - lo_raw) / 2 * 360 / 4095 * expand
        out[name] = (round(-span + margin, 1), round(span - margin, 1))
    return out


def clamp(value: float, lo: float, hi: float) -> float:
    """越界判断"""
    return max(lo, min(hi, value))

class Arm:
    """lerobot SO-101 的薄封装。只做三件事：读状态、发目标、限速移动。"""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        rc = cfg.get("robot", {})
        self.port = rc.get("port", "COM24")
        self.robot_id = rc.get("id", "my_awesome_follower_arm")
        self.robot_type = rc.get("type", "so101_follower")
        self.control_hz = float(rc.get("control_hz", 30))
        self.max_step_deg = float(rc.get("max_step_deg", 4.0))
        self._robot = None

    # -- 连接 -- #
    def connect(self) -> "Arm":
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ModuleNotFoundError as exc:
            import sys

            raise RuntimeError(
                "这个 Python 里没有 lerobot。\n"
                f"  当前解释器: {sys.executable}\n"
                "  正确用法（绝对路径，不依赖 conda activate）:\n"
                "    C:\\Users\\wlc\\miniconda3\\envs\\lerobot\\python.exe -m so101_evolve.<模块> ...\n"
                "  或者先 conda activate lerobot 再确认 python -c \"import sys;print(sys.executable)\""
            ) from exc

        if self.robot_type not in ("so101_follower", "so100_follower"):
            raise NotImplementedError(f"暂不支持 robot.type={self.robot_type}")
        rc = self.cfg.get("robot", {})
        kwargs = {"port": self.port, "id": self.robot_id} 
        # 机器人标识（"my_awesome_follower_arm"）和端口号组成构造参数

        # 安全起见，默认断开时不松扭矩,不过 feetech 总线偶尔写不进 Torque_Enable。
        kwargs["disable_torque_on_disconnect"] = bool(
            rc.get("disable_torque_on_disconnect", False))
        self._robot = SO101Follower(SO101FollowerConfig(**kwargs))
        self._robot.connect()

        # 读标定文件确定限位（人工记录的数据竟然不准？）
        lim = limits_from_calibration(self.robot_id)
        if lim:
            LIMITS.update({k: v for k, v in lim.items() if k in LIMITS})
            print("限位已按标定文件更新：" +
                  "  ".join(f"{k}={v[0]:.0f}..{v[1]:.0f}" for k, v in lim.items()))
        override = rc.get("limits") or {}
        for k, v in override.items():
            if k in LIMITS and isinstance(v, (list, tuple)) and len(v) == 2:
                LIMITS[k] = (float(v[0]), float(v[1]))
        if override:
            print("限位已按 config.robot.limits 覆盖")

        return self

    def release_torque(self) -> bool:
        """断开舵机力矩（松手状态）。任务结束后调用，避免长时间堵转发热烧舵机。"""
        try:
            if self._robot is None:
                return False
            self._robot.bus.disable_torque(num_retry=2)
            print("  已释放舵机力矩（机械臂会自然下垂，这是正常的）")
            return True
        except Exception as exc:
            print(f"  ⚠ 释放力矩失败: {type(exc).__name__}: {exc}")
            return False

    def disconnect(self) -> None:
        if self._robot is None:
            return
        robot, self._robot = self._robot, None
        try:
            robot.disconnect()
        except Exception as exc:  # 总线掉一帧不该让整个程序崩在收尾阶段
            print(f"⚠ 断开连接时出错（机械臂保持当前位置）: {type(exc).__name__}: {exc}")

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.disconnect()
    # Python 的 with 协议规定：__exit__ 返回 truthy 值时抑制异常，返回 falsy（None/False）时异常继续传播

    # -- 状态 -- #
    def state(self) -> dict[str, float]:
        """读取舵机状态，并筛选出六个角度信息组成字典"""
        if self._robot is None:
            raise RuntimeError("Arm 未连接")
        obs = self._robot.get_observation()
        out = {}
        for k, v in obs.items():
            if not k.endswith(".pos"): # 只筛选出位置信息
                continue
            name = k[:-4]
            val = float(v)
            # 舵机会多圈计数溢出（ elbow 读到过 +457°），回绕到 (-180, 180]
            # 否则喂给运动学模型会解出完全错误的姿态，机械臂猛地甩向限位
            if name in JOINTS and not (-180.0 <= val <= 180.0):
                wrapped = ((val + 180.0) % 360.0) - 180.0
                print(f"⚠ {name} 读数 {val:+.1f}° 超出单圈范围，回绕为 {wrapped:+.1f}°")
                val = wrapped
            out[name] = val
        return out

    def stream(self, target: dict[str, float]) -> None:
        """直接下发一个姿态，不做插值
        遥操作/伺服用，频率由外部控制。"""
        if self._robot is None:
            raise RuntimeError("Arm 未连接")
        cur = self.state()
        action = {}
        for name in JOINTS:
            lo, hi = LIMITS[name]
            action[f"{name}.pos"] = clamp(float(target.get(name, cur.get(name, 0.0))), lo, hi)
        self._robot.send_action(action)

    def move_to(self, target: dict[str, float]) -> dict[str, float]:
        """线性插值到目标关节角。每步不超过 max_step_deg，避免猛冲。"""
        start = self.state()
        goal = {}
        for name in JOINTS:
            if name not in target:
                goal[name] = start.get(name, 0.0)
                continue
            lo, hi = LIMITS[name]
            goal[name] = clamp(float(target[name]), lo, hi)

        deltas = {n: goal[n] - start.get(n, 0.0) for n in JOINTS}
        biggest = max(abs(d) for d in deltas.values())
        steps = max(1, int(math.ceil(biggest / self.max_step_deg)))
        period = 1.0 / self.control_hz

        for i in range(1, steps + 1):
            t = i / steps
            # 余弦缓动：起步和收尾都慢，中间快。线性插值会在起停瞬间产生冲击，
            # 现在没有重力补偿，机械臂摇晃严重。
            alpha = 0.5 - 0.5 * math.cos(math.pi * t)
            action = {f"{n}.pos": start.get(n, 0.0) + deltas[n] * alpha for n in JOINTS}
            self._robot.send_action(action)
            time.sleep(period)
        return goal


class Driver:
    """唯一的下发出口。两个方法，区别只在"谁负责插值"：

      send()      平滑走到目标：交给 Arm.move_to（内部余弦 + 每步限幅）
      send_raw()  直接下发：调用方已经自己插值过了（move_xyz 的直线流）
    """

    def __init__(self, arm: Arm):
        self.arm = arm
        self.last: dict[str, float] | None = None

    def state(self) -> dict:
        return {k: round(v, 1) for k, v in self.arm.state().items()}

    def _clamp(self, target: dict) -> dict:
        out, warned = {}, []
        for n, v in target.items():
            lo, hi = LIMITS.get(n, (-180.0, 180.0))
            c = clamp(float(v), lo, hi)
            if abs(c - float(v)) > 0.5:
                warned.append(f"{n} {float(v):+.1f}->{c:+.1f}")
            out[n] = c
        if warned:
            print("    限位钳制: " + "  ".join(warned))
        return out

    def send(self, target: dict, note: str = "") -> dict:
        clamped = self._clamp(target)
        self.last = dict(clamped)
        return self.arm.move_to(clamped)

    def send_raw(self, target: dict) -> dict:
        clamped = self._clamp(target)
        self.last = dict(clamped)
        # lerobot 的 action 键必须带 '.pos'，这是 Arm.move_to 里的约定
        self.arm._robot.send_action({f"{k}.pos": v for k, v in clamped.items()})
        return clamped
