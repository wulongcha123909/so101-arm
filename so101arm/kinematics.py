"""运动学与姿态解算：板坐标 (X,Y,Z) ↔ 六关节角。

纯计算层——**不碰串口、不读 argparse、不写文件**（只有一个只读缓存）。
依赖的标定参数来自 runs/calib/base_transform.json。

从 calib_base.py 抽出（第 1 步重构）。calib_base 通过
`from .kinematics import ...` 继续使用同名函数，行为完全不变。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# 标定数据（只读）
POINTS_FILE = Path("runs/calib/touch_points.json")
OUT_FILE = Path("runs/calib/base_transform.json")

# 腕滚关节的机械限位（度）
ROLL_LIMIT = 207.0

# 残差修正的只读缓存
_RESID = None
_RESID_LOADED = False


def _fk_raw(L1: float, L2: float, lift: float, elbow: float,
            wrist: float = 0.0, Lt: float = 0.0,
            o_lift: float = 0.0, o_elbow: float = 0.0,
            o_wrist: float = 0.0) -> tuple[float, float]:
    """(水平半径 R, 高度 Z)。

    三个关键经验（都被数据证明过）：
      1. **肘和腕的符号和 lerobot 示例相反**。用示例的符号做物理拟合，平面残差
         22.8mm；把肘取反、腕取反后降到 2.9-5.3mm。符号错了加偏移补偿不了。
      2. 关节零点必须是待解参数，不能照抄示例的常数。
      3. 腕到尖端有一段偏移 Lt，方向由腕角决定，漏掉它会让 L2 被误估。
    """
    import math

    theta1 = math.radians(90.0 - lift) + o_lift
    theta2 = math.radians(90.0 - elbow) + o_elbow
    theta3 = math.radians(-wrist) + o_wrist
    r = (L1 * math.cos(theta1) + L2 * math.cos(theta1 + theta2)
         + Lt * math.cos(theta1 + theta2 + theta3))
    z = (L1 * math.sin(theta1) + L2 * math.sin(theta1 + theta2)
         + Lt * math.sin(theta1 + theta2 + theta3))
    return r, z


def pose_from_xyz(p: np.ndarray, X: float, Y: float, Z: float,
                  wrist: float = 0.0,
                  pose0: tuple[float, float, float] = (0.0, 10.0, 30.0),
                  bounds: tuple[tuple[float, float], ...] | None = None
                  ) -> tuple[float, float, float]:
    """反解：给定基座坐标 (X,Y,Z) 和腕角，求 (pan, lift, elbow)。

    bounds 很重要：这个模型有多解，不限制的话优化器会跑到 lift=-174°、
    elbow=+149° 那种完全不同的形态上（虽然数学上满足方程，物理上毫无意义）。
    调用方应该传入"采点时的关节包络"，保证解落在标定覆盖的形态附近。
    """
    from scipy.optimize import least_squares

    L1, L2, Lt, s_pan, d_pan, o1, o2, o3, tx, ty, z0 = p

    def res(q):
        pan, lift, elbow = q
        R, Zp = _fk_raw(L1, L2, float(lift), float(elbow), wrist, Lt, o1, o2, o3)
        phi = np.radians(s_pan * float(pan) + d_pan)
        return np.array([R * np.cos(phi) + tx - X,
                         R * np.sin(phi) + ty - Y,
                         Zp + z0 - Z])

    x0 = np.clip(np.array(pose0, float),
                 [b[0] for b in bounds] if bounds else -np.inf,
                 [b[1] for b in bounds] if bounds else np.inf)
    out = least_squares(res, x0, bounds=(
        ([b[0] for b in bounds] if bounds else -np.inf,
         [b[1] for b in bounds] if bounds else np.inf)),
        method="trf", max_nfev=8000)
    return tuple(float(v) for v in out.x)


def pose_from_xyz_axis(p: np.ndarray, X: float, Y: float, Z: float,
                       tool_deg: float = -90.0,
                       pose0: tuple[float, float, float, float] = (0.0, 10.0, 30.0, 79.0),
                       bounds: tuple[tuple[float, float], ...] | None = None
                       ) -> tuple[float, float, float, float]:
    """反解 (pan, lift, elbow, wrist)，并**强制工具轴与水平面夹角 = tool_deg**。

    `tool_deg = -90` 表示工具竖直向下（在桌面上抓方块时想要的姿态）。
    `pose0` 与 `bounds` 的约定与 `pose_from_xyz` 一致：都是 (pan, lift, elbow) 三元组，
    腕角初值由 pose0 的第 4 项给出（默认 79）。

    和 `pose_from_xyz` 的区别：那边 wrist 是**输入**（3 未知数解 3 个位置约束）；
    这边 wrist 是**未知数**（3 未知数解 2 个位置约束 R/Z + 1 个朝向约束）。
    pan 只由方向决定，解析算出，不进优化器——否则多解会跑到别的方位角上。

    为什么需要它：wrist 固定时，沿同一半径竖直上下会让三段角之和变化，
    工具轴跟着摆（实测在 -77° ~ -98° 之间摆动 21°）。凡是**沿直线运动**的时刻
    （垂直下降、垂直抬起），工具轴必须与运动方向平行，否则是斜着切进去。
    """
    from scipy.optimize import least_squares

    L1, L2, Lt, s_pan, d_pan, o1, o2, o3, tx, ty, z0 = p

    # 注意：模型里 phi 用**度**（见 _fk_raw 的 np.radians(s_pan*pan + d_pan)），
    # 所以 atan2 的结果必须先转成度，否则 pan 会差 57.3 倍。
    phi = math.degrees(math.atan2(Y - ty, X - tx))
    pan = (phi - d_pan) / s_pan
    R_t = math.hypot(X - tx, Y - ty)

    def tool_angle(lift: float, elbow: float, wrist: float) -> float:
        return math.degrees(math.radians(90.0 - lift) + o1
                            + math.radians(90.0 - elbow) + o2
                            + math.radians(-wrist) + o3)

    def res(q):
        lift, elbow, wrist = q
        R, Zp = _fk_raw(L1, L2, lift, elbow, wrist, Lt, o1, o2, o3)
        # 注意 z0：与 pose_from_xyz 保持同一约定（Zp + z0 才是板坐标系的 Z）
        return np.array([R - R_t, Zp + z0 - Z,
                         tool_angle(lift, elbow, wrist) - tool_deg])

    # 未知量顺序是 (lift, elbow, wrist)，所以取 bounds 的第 2、3 项。
    # 碰点包络是在桌面高度采的，覆盖不到"高位 + 竖直工具"这种姿态，
    # 所以允许**渐进放宽**：8° → 20° → 40°，取第一个能解出的。
    if bounds and len(bounds) >= 3:
        base_lo = [float(bounds[1][0]), float(bounds[2][0]), -118.0]
        base_hi = [float(bounds[1][1]), float(bounds[2][1]), 118.0]
    else:
        base_lo, base_hi = [-120.0, -120.0, -118.0], [120.0, 120.0, 118.0]

    wrist_seed = float(pose0[3]) if len(pose0) > 3 else 79.0
    best = None
    for widen in (8.0, 20.0, 40.0):
        lo = [base_lo[0] - widen, base_lo[1] - widen, base_lo[2]]
        hi = [base_hi[0] + widen, base_hi[1] + widen, base_hi[2]]
        x0 = np.clip(np.array([pose0[1], pose0[2], wrist_seed], float), lo, hi)
        out = least_squares(res, x0, bounds=(lo, hi), method="trf", max_nfev=20000)
        residual = float(np.linalg.norm(res(out.x)))
        if best is None or residual < best[1]:
            best = (out.x, residual)
        if residual <= 0.5:
            break

    x, residual = best
    lift, elbow, wrist = (float(v) for v in x)

    if residual > 0.5:
        # 这个点做不到指定朝向：退回固定腕角，并明确告知，不静默将就。
        # 常见原因是几何不可达：工具竖直时手腕必须被顶高 Lt（工具长度），
        # 于是两连杆要够到的半径变大，超出 L1+L2。远端 + 高位 + 竖直三者
        # 同时成立时必然发生，属于物理限制而不是求解失败。
        print(f"    ⚠ 工具轴 {tool_deg:+.0f}° 在该点几何不可达（残差 {residual:.2f}），"
              f"退回固定腕角 {wrist_seed:.0f}°")
        pan2, lift2, elbow2 = pose_from_xyz(p, X, Y, Z, wrist=wrist_seed,
                                           pose0=(pose0[0], pose0[1], pose0[2]),
                                           bounds=bounds)
        return pan2, lift2, elbow2, wrist_seed

    return pan, lift, elbow, wrist


def _load_calibration() -> tuple[np.ndarray, float]:
    if not OUT_FILE.exists():
        raise SystemExit(f"没有 {OUT_FILE}，先跑 --fit --physical")
    data = json.loads(OUT_FILE.read_text(encoding="utf-8"))
    if data.get("mode") != "physical":
        raise SystemExit("当前标定不是物理模式，先跑 --fit --physical")
    return np.asarray(data["params"], float), float(data.get("z_scale", 1.0))


def predict_physical(p: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """物理模型的前向：关节角 → 板坐标 (X, Y, Z)。joints 列 (pan, lift, elbow[, wrist])。"""
    L1, L2, Lt, s_pan, d_pan, o1, o2, o3, tx, ty, z0 = p
    has_wrist = joints.shape[1] >= 4
    out = []
    for j in joints:
        wrist = float(j[3]) if has_wrist else 0.0
        R, Z = _fk_raw(L1, L2, float(j[1]), float(j[2]), wrist, Lt, o1, o2, o3)
        phi = np.radians(s_pan * float(j[0]) + d_pan)
        out.append([R * np.cos(phi) + tx, R * np.sin(phi) + ty, Z + z0])
    return np.asarray(out, float)


def apply_residual(coef: np.ndarray, meta: dict, X: float, Y: float) -> tuple[float, float]:
    """给定期望的板坐标，返回应该下达给模型的目标（已扣掉系统残差）。"""
    cxm, cym = meta["center"]
    s = meta["scale"]
    xc, yc = (X - cxm) / s, (Y - cym) / s
    b = np.array([1.0, xc, yc, xc * yc, xc * xc, yc * yc])
    return float(X - b @ coef[0]), float(Y - b @ coef[1])


def _residual() -> tuple[np.ndarray, dict] | None:
    """懒加载残差修正（存在 base_transform.json 的 resid 字段里）。"""
    global _RESID, _RESID_LOADED
    if not _RESID_LOADED:
        _RESID_LOADED = True
        try:
            d = json.loads(OUT_FILE.read_text(encoding="utf-8"))
            r = d.get("resid")
            if r:
                _RESID = (np.asarray(r["coef"], float), r["meta"])
        except (OSError, json.JSONDecodeError, KeyError):
            _RESID = None
    return _RESID


def _load_affine() -> tuple[np.ndarray, np.ndarray] | None:
    try:
        d = json.loads(OUT_FILE.read_text(encoding="utf-8"))
        a = d.get("affine")
        if a:
            return np.asarray(a["M"], float), np.asarray(a["t"], float)
    except (OSError, json.JSONDecodeError):
        pass
    return None


def _bounds_and_seed(X: float, Y: float):
    pts = json.loads(POINTS_FILE.read_text(encoding="utf-8")) if POINTS_FILE.exists() else []
    if not pts:
        raise SystemExit(f"没有 {POINTS_FILE}，反解缺少关节包络约束")
    J = np.array([[q["pan"], q["lift"], q["elbow"]] for q in pts], float)
    margin = 12.0
    bounds = ((J[:, 0].min() - 25, J[:, 0].max() + 25),
              (J[:, 1].min() - margin, J[:, 1].max() + margin),
              (J[:, 2].min() - margin, J[:, 2].max() + margin))
    d = np.hypot(np.array([q["X"] for q in pts]) - X, np.array([q["Y"] for q in pts]) - Y)
    return bounds, J[int(np.argmin(d))]


def _roll_for(pan: float, roll0: float, sign: float) -> float:
    """保持夹爪世界朝向不变：底座转多少，腕滚反向补回去。"""
    return roll0 - sign * pan


def _roll_for_yaw(pan: float, yaw: float, sign: float, jaw_offset: float = 0.0) -> float:
    """让夹爪在世界坐标里指向 yaw（度）。

    夹爪朝向和 pan、wrist_roll 的关系：yaw = pan + sign·roll，
    所以 roll = sign·(yaw + jaw_offset − pan)。sign² = 1。

    sign 的符号取实测：这台机器上补偿方向是反的，所以默认 −1。
    """
    return sign * (yaw + jaw_offset - pan)
