"""原子动作：一个动作一个方法，全部余弦插值，一个连接跑到底。

约定（都是踩过坑才写死的）：
  · 每个方法只改它该改的关节，其余关节保持当前值
  · 插值都用 s = (1-cos(πt))/2：两端速度为 0，起停不冲击
  · 移动插的是**笛卡尔直线**（每步反解一次），旋转插的是关节角
  · 状态从舵机实时读，不缓存"上次指令"（缓存过就会搬着块把夹爪张开）

用法：
    with Atoms() as a:
        a.move_xyz(60, 80, 90)     # 板坐标 mm
        a.wrist(70)                # 腕俯仰
        a.roll(88)                 # 夹爪绕工具轴转到 88°
        a.gripper(open=False)      # 合爪
        a.home()
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .hardware import LIMITS, Arm, Driver
from .kinematics import (_bounds_and_seed, _load_calibration, pose_from_xyz,
                         pose_from_xyz_axis, predict_physical)

CONFIG = Path("config.json")
PAUSE_S = 0.5                      # 每个动作结束后的停顿（秒）
REST_FALLBACK = {"shoulder_pan": 0.1, "shoulder_lift": -98.4, "elbow_flex": 93.4,
                 "wrist_flex": 67.5, "wrist_roll": 3.9}
KEYS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def ease(t: float) -> float:
    """余弦缓动：0→1，两端速度为 0。"""
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


class Atoms:
    def __init__(self, config: str | Path = CONFIG):
        self.cfg = json.loads(Path(config).read_text(encoding="utf-8"))
        r = self.cfg.get("robot", {})
        a = self.cfg.get("agent", {})
        self.hz = float(r.get("control_hz", 30))
        self.z_scale = 1.0
        self.arm: Arm | None = None
        self.drv: Driver | None = None
        self.rest = {**REST_FALLBACK,
                     **{k: float(v) for k, v in (r.get("rest_joints") or {}).items()
                        if k in REST_FALLBACK}}
        self.pause = float(a.get("arm_pause") or PAUSE_S)
        zf = a.get("z_fix") or {}
        self.z_a = float(zf.get("a", 1.0) or 1.0)
        self.z_b = float(zf.get("b", 0.0) or 0.0)
        self.open_deg = float(r.get("gripper_open", 45.0))
        self.close_deg = float(a.get("grasp_close_deg", 13.0))
        self.roll_sign = float(a.get("roll_sign", -1.0))

    # ---------------- 连接 ---------------- #
    def __enter__(self) -> "Atoms":
        # 舵机偶发掉线（尤其 gripper）→ 重连 3 次，别让一次抖动毁掉整条流程
        last = None
        for attempt in range(4):
            try:
                self.arm = Arm(self.cfg).connect()
                self.drv = Driver(self.arm)
                if attempt:
                    print(f"  （第 {attempt + 1} 次连接成功）")
                return self
            except Exception as exc:
                last = exc
                if attempt < 3:
                    print(f"  ⚠ 连接失败，0.8s 后重试：{type(exc).__name__}")
                    time.sleep(1.5)
        raise RuntimeError(f"连不上机械臂（试了 4 次）：{last}")

    def __exit__(self, *exc) -> None:
        if self.arm is not None:
            self.arm.disconnect()

    # ---------------- 读状态 ---------------- #
    def joints(self) -> dict:
        st = self.drv.state()
        return {k: float(st.get(k, 0.0)) for k in KEYS + ("gripper",)}

    def tcp(self) -> tuple[float, float, float]:
        p, self.z_scale = _load_calibration()
        j = self.drv.state()
        x, y, z = predict_physical(p, np.array([[
            j["shoulder_pan"], j["shoulder_lift"], j["elbow_flex"],
            j.get("wrist_flex", 0.0)]]))[0]
        # Z 标定：模型高度 → 真实高度（用卷尺样本拟出来的直线）
        return float(x), float(y), self.z_a * float(z) * self.z_scale + self.z_b

    def set_z_fix(self, a: float, b: float = 0.0) -> None:
        """运行时改 Z 标定（a=1, b=0 就是关掉）。"""
        self.z_a = float(a)
        self.z_b = float(b)

    def _model_z(self, z_real: float) -> float:
        """真实高度 → 模型高度（反解的输入）。"""
        return (float(z_real) - self.z_b) / (self.z_a * self.z_scale)

    # ---------------- 内部：余弦插值下发 ---------------- #
    def _stream(self, target: dict, duration: float) -> None:
        start = self.joints()
        n = max(2, int(max(0.12, duration) * self.hz))
        for i in range(1, n + 1):
            s = ease(i / n)
            cmd = {k: start[k] + (target.get(k, start[k]) - start[k]) * s
                   for k in KEYS + ("gripper",)}
            self.drv.send_raw(cmd)
            time.sleep(1.0 / self.hz)

    def tool_deg(self, joints: dict | None = None) -> float:
        """当前**工具轴相对桌面**的角度（-90 = 竖直向下）。

        公式和 motion.py 里一致：tool = (90-lift) + (90-elbow) + (-wrist) + 三个常数。
        注意：**固定 wrist_flex 不等于固定世界朝向** —— 臂伸直/收拢时 lift/elbow 变了，
        工具轴就跟着歪。要竖直，必须每步反解出对应的 wrist_flex。
        """
        p, _ = _load_calibration()
        j = joints or self.joints()
        t1 = math.radians(90.0 - j["shoulder_lift"]) + p[5]
        t2 = math.radians(90.0 - j["elbow_flex"]) + p[6]
        t3 = math.radians(-j["wrist_flex"]) + p[7]
        return math.degrees(t1 + t2 + t3)

    def _solve(self, p, x: float, y: float, z: float, tool: float | None,
               seed: tuple, wrist0: float) -> tuple[float, float, float, float, bool]:
        """解一个点：优先满足工具轴，解不出来就退回固定腕角。

        返回 (pan, lift, elbow, wrist, 是否保住了工具轴)。
        退回时必须保证**点位是对的** —— 宁可歪一点，也不能没走到。
        """
        bounds, _ = _bounds_and_seed(x, y)
        seed3 = (seed[0], seed[1], seed[2])
        zm = self._model_z(z)
        pan0, lift0, elbow0 = pose_from_xyz(p, x, y, zm,
                                           wrist0, pose0=seed3, bounds=bounds)
        if tool is None:
            return pan0, lift0, elbow0, wrist0, True
        try:
            # 这个函数解不出来时会自己 print 一行警告；插值几十步会刷屏，这里静音
            import contextlib as _ctx
            import io as _io

            with _ctx.redirect_stdout(_io.StringIO()):
                pan, lift, elbow, wrist = pose_from_xyz_axis(
                    p, x, y, zm, float(tool),
                    pose0=(pan0, lift0, elbow0, wrist0), bounds=bounds)
            est = predict_physical(p, np.array([[pan, lift, elbow, wrist]]))[0]
            if math.dist(est[:3], (x, y, zm)) <= 3.0:
                return pan, lift, elbow, wrist, True
        except Exception:
            pass
        return pan0, lift0, elbow0, wrist0, False

    def _settle(self, why: str = "") -> None:
        """每个动作后停一下：让伺服走完、让镜头稳定、让下一次读数是真的。"""
        time.sleep(self.pause)

    def _send(self, pan: float, lift: float, elbow: float,
              wrist: float, roll: float, grip: float) -> None:
        self.drv.send_raw({"shoulder_pan": pan, "shoulder_lift": lift,
                           "elbow_flex": elbow, "wrist_flex": wrist,
                           "wrist_roll": roll, "gripper": grip})

    # ---------------- 原子 ①：板坐标直线移动 ---------------- #
    def move_xyz(self, x: float, y: float, z: float, *,
                 speed: float = 90.0, grip: float | None = None,
                 tool: float | None = -90.0) -> dict:
        """走到板坐标 (x, y, z)。笛卡尔直线 + 每步反解，最后精确补一次。

        grip：移动过程中用哪个夹爪角。默认用当前读到的值；
              夹住东西后**必须传夹持角**，否则会把"读到 16°"当目标发下去，
              夹持力就没了（块会滑）。
        """
        p, self.z_scale = _load_calibration()
        s0 = self.joints()
        start = self.tcp()
        roll = s0["wrist_roll"]
        grip = s0["gripper"] if grip is None else float(grip)
        duration = max(0.35, min(2.6, math.dist(start, (x, y, z)) / max(20.0, speed)))
        n = max(2, int(duration * self.hz))

        # 工具轴钉死：整段移动里夹爪相对桌面的朝向不变（默认 -90° = 竖直向下）
        tool = float(tool) if tool is not None else self.tool_deg(s0)
        seed = (s0["shoulder_pan"], s0["shoulder_lift"], s0["elbow_flex"],
                s0["wrist_flex"])
        lost_axis = 0
        for i in range(1, n + 1):
            t = ease(i / n)
            px = start[0] + (x - start[0]) * t
            py = start[1] + (y - start[1]) * t
            pz = start[2] + (z - start[2]) * t
            pan, lift, elbow, wrist, kept = self._solve(p, px, py, pz, tool,
                                                        seed, wrist0=s0["wrist_flex"])
            if not kept:
                lost_axis += 1
            seed = (pan, lift, elbow, wrist)
            self._send(pan, lift, elbow, wrist, roll, grip)
            time.sleep(1.0 / self.hz)

        pan, lift, elbow, wrist, kept = self._solve(p, x, y, z, tool, seed,
                                                    wrist0=s0["wrist_flex"])
        if not kept:
            lost_axis += 1
        self._send(pan, lift, elbow, wrist, roll, grip)
        self._settle("move_xyz")
        if lost_axis:
            print(f"    ⚠ 有 {lost_axis}/{n + 1} 个插值点解不出工具轴 {tool:+.0f}°，"
                  f"已退回固定腕角（点位仍然生效）")
        return {"tcp": self.tcp(), "joints": self.joints(),
                "tool_kept": not lost_axis}

    # ---------------- 原子 ②：腕部俯仰 ---------------- #
    def wrist(self, flex: float, *, speed: float = 45.0) -> dict:
        cur = self.joints()["wrist_flex"]
        self._stream({"wrist_flex": float(flex)},
                     max(0.2, abs(flex - cur) / max(10.0, speed)))
        self._settle("wrist")
        return self.joints()

    # ---------------- 原子 ③：夹爪旋转（绕工具轴） ---------------- #
    def roll(self, yaw: float, *, speed: float = 70.0) -> dict:
        cur = self.joints()["wrist_roll"]
        target = self._nearest(self._roll_for(yaw), cur)
        self._stream({"wrist_roll": target},
                     max(0.5, abs(target - cur) / max(10.0, speed)))
        self._settle("roll")
        return self.joints()

    def roll_deg(self, deg: float, *, speed: float = 70.0,
                 nearest_to: float | None = None) -> dict:
        """直接把 wrist_roll 转到指定角度。

        nearest_to 给了就按它取等价角（默认按当前角度），用来"少转一点"。
        """
        cur = self.joints()["wrist_roll"]
        ref = cur if nearest_to is None else float(nearest_to)
        target = self._nearest(float(deg), ref)
        self._stream({"wrist_roll": target},
                     max(0.2, abs(target - cur) / max(10.0, speed)))
        self._settle("roll_deg")
        return self.joints()

    def _roll_for(self, yaw: float) -> float:
        from .kinematics import _roll_for_yaw

        pan = self.joints()["shoulder_pan"]
        return float(_roll_for_yaw(pan, float(yaw), self.roll_sign, 0.0))

    @staticmethod
    def _nearest(raw: float, cur: float, symmetry: float = 90.0) -> float:
        """取离当前最近的**等价角**，再夹进限位。

        等价角 = raw + k·symmetry（正方形块 90° 一循环），不是"四舍五入到 90 的倍数"。
        搞错这一点会把 30° 直接抹成 0°（夹爪根本没转）。
        """
        step = float(symmetry) if symmetry and symmetry > 0 else 360.0
        best = min((raw + k * step for k in range(-4, 5)),
                   key=lambda v: abs(v - cur))
        lo, hi = LIMITS.get("wrist_roll", (-207.0, 207.0))
        return max(lo, min(hi, round(best, 1)))

    # ---------------- 原子 ④：夹爪开闭 ---------------- #
    def gripper(self, open: bool | None = None, deg: float | None = None) -> dict:
        target = float(deg) if deg is not None else (
            self.open_deg if (open is None or open) else self.close_deg)
        cur = self.joints()["gripper"]
        self._stream({"gripper": target}, max(0.15, abs(target - cur) / 120.0))
        self._settle("gripper")
        now = self.joints()["gripper"]
        return {"gripper": now, "target": target, "press": round(now - target, 1)}

    def grip_open(self) -> dict:
        return self.gripper(open=True)

    def grip_close(self) -> dict:
        return self.gripper(open=False)

    # ---------------- 原子 ⑤：归位 ---------------- #
    def home(self, *, speed: float = 55.0) -> dict:
        """回休息位：先收腕 → 再伸直 → 最后折臂（分段走，避免折叠路径穿身）。"""
        cur = self.joints()
        self._stream({"wrist_flex": self.rest["wrist_flex"],
                      "wrist_roll": self.rest["wrist_roll"]}, 0.5)
        self._stream({"shoulder_pan": 0.0, "shoulder_lift": -10.0,
                      "elbow_flex": 20.0}, 0.9)
        dur = max(0.6, (abs(cur["shoulder_lift"] - self.rest["shoulder_lift"])
                        + abs(cur["elbow_flex"] - self.rest["elbow_flex"]))
                  / max(20.0, speed))
        self._stream({"shoulder_pan": self.rest["shoulder_pan"],
                      "shoulder_lift": self.rest["shoulder_lift"],
                      "elbow_flex": self.rest["elbow_flex"]}, dur)
        self._settle("home")
        return self.joints()
