"""最小智能体，三步（高度都以桌面 Z=0 为基准）：

  第一步 look    归位 → 看一眼桌面 → 结果写到 runs/scene.json
  第二步 grasp   读存档 → 接近 → 夹取 → 抬到搬运高度
  第三步 place   读存档 → 送到目标块上方 → 放下 → 退回

抓取（每个移动都用同一个偏移点）：
  ① 张开夹爪
  ② 到块心上方 (X, Y, HOVER_Z)
  ③ 转腕对齐块角
  ④ 沿夹爪两指连线方向让开 grasp_offset_mm()，横移到该点
  ⑤ 垂直下降到 GRASP_Z
  ⑥ 合爪，读压紧量判断夹没夹到
  ⑦ 抬到 LIFT_Z（夹持角保持）

放置（和抓取对称）：
  ① 到目标块心上方（不够高先补抬）
  ② 转腕：当前块朝向 → 目标块角度
  ③ 沿夹爪连线让开 grasp_offset_mm()
  ④ 下降到 PLACE_Z
  ⑤ 张开夹爪
  ⑥ 沿夹爪连线再往外退 GRASP_NORMAL
  ⑦ 上升到搬运高度

用法：
    python -m so101arm.agent_loop                                  # look + grasp（只看，不动臂）
    python -m so101arm.agent_loop --move                           # look + grasp，真的抓
    python -m so101arm.agent_loop --move --color red --to yellow   # 一条命令：look→抓→放
    python -m so101arm.agent_loop --step look                      # 只做第一步
    python -m so101arm.agent_loop --step grasp --move              # 只做第二步（读上次存档）
    python -m so101arm.agent_loop --step place --color yellow --move   # 只做第三步
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from contextlib import nullcontext
from pathlib import Path

from .atoms import Atoms
from . import verify
from .skills import format_result, look

CONFIG = Path("config.json")
SCENE_FILE = Path("runs/scene.json")     # 第一步存这里，第二步/第三步读这里

# ---- 抓取 ----
HOVER_Z = 80.0                  # 块心上方悬停高度
DESCEND = 70.0                  # 下降多少
GRASP_Z = HOVER_Z - DESCEND     # = 20，下降后的工具点高度
LIFT_Z = 80.0                   # 抓起来之后抬到多高（搬运高度）
HOLD_TOL = 0.8                  # 压紧量 >= 这个值算夹到了
CLOSE_DEG = 13.0                # 合爪目标角（搬运用它保持夹持力）
TOOL_DEG = -90.0                # 工具轴：-90 = 竖直向下（夹爪始终垂直桌面）
GRASP_NORMAL = 0             # 夹取时沿夹爪连线让开多少 mm
GRASP_EXTRA_MM = 12.0           # 再沿同一条线加多少 mm（和上面叠加）
DOWN_DIR = (-1.0, 0.0)          # "向下"在板坐标里的方向（实测：板 -X）
JAW_LINE_DEG = 0.0              # 夹爪连线方向 = 手腕朝向 + 这个角度（实测 0）

# ---- 放置 ----
PLACE_Z = 35.0                  # 放置高度（工具点离桌面）


# --------------------------------------------------------------------------- #
# 几何小工具
# --------------------------------------------------------------------------- #
def _unit(deg: float) -> tuple[float, float]:
    """角度 → 朝"向下"那一侧的单位向量（板坐标）。"""
    th = math.radians(float(deg) + JAW_LINE_DEG)
    nx, ny = math.cos(th), math.sin(th)
    if nx * DOWN_DIR[0] + ny * DOWN_DIR[1] < 0:
        nx, ny = -nx, -ny
    return nx, ny


def normal_point(x: float, y: float, angle: float | None,
                 mm: float) -> tuple[float, float]:
    """从块心沿"块边法线"让开 mm（取朝下那侧）。"""
    if angle is None:
        return x, y
    nx, ny = _unit(float(angle))
    return x + mm * nx, y + mm * ny


def grasp_offset_mm() -> float:
    """夹取点沿连线总共让开多少毫米。"""
    return GRASP_NORMAL + GRASP_EXTRA_MM


def jaw_line_dir(pan: float, roll: float, sign: float) -> tuple[float, float]:
    """夹爪两指连成的直线的方向（单位向量，取朝下那侧）。

    手腕朝向 yaw = pan + sign·wrist_roll（和 kinematics._roll_for_yaw 互逆），
    夹爪连线 = yaw + JAW_LINE_DEG。
    """
    return _unit(float(pan) + float(sign) * float(roll))


def grasp_point(x: float, y: float, angle: float | None,
                pan: float | None = None, roll: float | None = None,
                sign: float = -1.0) -> tuple[float, float]:
    """夹取点 = 块心沿夹爪连线让开 grasp_offset_mm()。

    给了 pan/roll 就用**实际关节**算方向；没给就退回按块角算。
    """
    mm = grasp_offset_mm()
    if pan is not None and roll is not None:
        nx, ny = jaw_line_dir(pan, roll, sign)
        return x + mm * nx, y + mm * ny
    return normal_point(x, y, angle, mm)


# --------------------------------------------------------------------------- #
# 第一步：look → 存档
# --------------------------------------------------------------------------- #
def step_look(cfg: dict, *, verbose: bool = True, home_first: bool = True,
              frame=None) -> dict:
    t0 = time.time()
    # 先归位：机械臂挡在镜头前会让模型看不见块（实测漏掉过一整个红块）
    if home_first:
        try:
            with Atoms() as a:
                if verbose:
                    print("  先归位（让开相机视线）")
                a.home()
        except Exception as exc:
            if verbose:
                print(f"  （归位失败，直接用相机：{type(exc).__name__}: {exc}）")
    res = look(cfg) if frame is None else look(cfg, frame)
    if verbose:
        print(format_result(res))
    payload = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ok": res.ok,
        "ms": res.ms,
        "image": res.image,
        "objects": res.objects,
        "error": res.error,
    }
    SCENE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCENE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                          encoding="utf-8")
    if verbose:
        print(f"  → 已存 {SCENE_FILE}（{len(res.objects)} 个块，"
              f"用时 {time.time() - t0:.1f}s）")
    # 这些只给界面看，不写进 scene.json（上面已经写完了）
    payload["prompt"] = res.prompt
    payload["raw"] = res.raw
    payload["summary"] = format_result(res)
    return payload


def load_scene() -> dict:
    if not SCENE_FILE.exists():
        raise SystemExit(f"没有 {SCENE_FILE}，先跑第一步：--step look")
    return json.loads(SCENE_FILE.read_text(encoding="utf-8"))


def _save_last_grasp(color: str, angle, wrist_roll: float,
                     grasped: bool | None = None,
                     press: float | None = None) -> dict | None:
    """记下手里的块，放置时用它推算要转多少腕。"""
    try:
        scene = load_scene()
        scene["last_grasp"] = {"color": color, "angle": angle,
                               "wrist_roll": round(float(wrist_roll), 1),
                               "grasped": grasped,
                               "press": None if press is None else round(float(press), 2)}
        SCENE_FILE.write_text(json.dumps(scene, ensure_ascii=False, indent=1),
                              encoding="utf-8")
        return scene["last_grasp"]
    except Exception:
        return None


def _target(scene: dict, color: str, out: dict) -> dict | None:
    """从存档里取目标块；取不到就把错误写进 out。"""
    obj = (scene.get("objects") or {}).get(color)
    if obj is None or "X" not in obj:
        out.update({"stage": "scene",
                    "error": f"存档里没有 {color}"
                             f"（有：{list(scene.get('objects') or {})}）"})
        return None
    return obj


def _print_plan(verbose: bool, scene: dict, color: str, head: str, plan: list) -> None:
    if not verbose:
        return
    print(f"  读存档 {SCENE_FILE}（{scene.get('ts')}）")
    print(head)
    print("  计划：")
    for i, txt in enumerate(plan, 1):
        print(f"    {i}. {txt}")


# --------------------------------------------------------------------------- #
# 第二步：读档 → 接近并夹取
# --------------------------------------------------------------------------- #
def step_grasp(cfg: dict, color: str, *, move: bool, home_first: bool,
               verbose: bool = True, offset_mm: float | None = None,
               roll_sign: float | None = None, no_roll: bool = False,
               session=None) -> dict:
    t0 = time.time()
    out: dict = {"ok": False, "color": color, "stage": "start"}

    scene = load_scene()
    obj = _target(scene, color, out)
    if obj is None:
        return out

    x0, y0 = float(obj["X"]), float(obj["Y"])
    ang = obj.get("angle")
    do_roll = (ang is not None) and (not no_roll)
    off = float(offset_mm) if offset_mm is not None else grasp_offset_mm()
    px, py = grasp_point(x0, y0, ang)
    out.update({"x": round(px, 1), "y": round(py, 1),
                "x_center": x0, "y_center": y0, "offset_mm": off, "angle": ang,
                "image": scene.get("image"), "scene_ts": scene.get("ts")})

    plan = ["张开夹爪", f"到块心上方 ({x0:.1f},{y0:.1f},{HOVER_Z:.0f})"]
    if do_roll:
        plan.append(f"转腕对齐 {ang:.0f}°")
    plan += [f"沿夹爪连线让开 {off:.0f}mm → ({px:.1f},{py:.1f})",
             f"垂直下降到 {GRASP_Z:.0f}",
             "合爪",
             f"抬起 {LIFT_Z - GRASP_Z:.0f}mm 到 {LIFT_Z:.0f}"]
    out["plan"] = plan
    _print_plan(verbose, scene, color,
                f"  目标 {color}: 块心({x0:.1f},{y0:.1f}) 角度 {ang}°", plan)

    if not move:
        out.update({"ok": True, "stage": "dry_run"})
        return out

    close_deg = _close_deg(cfg)
    own = session is None
    with (Atoms() if own else nullcontext(session)) as a:
        if home_first:
            if verbose:
                print("  先归位（让开相机视线）")
            a.home()

        out["stage"] = "open"
        if verbose:
            print("  ① 张开夹爪")
        a.gripper(open=True)

        out["stage"] = "hover_center"
        if verbose:
            print(f"  ② 到块心上方 ({x0:.1f},{y0:.1f},{HOVER_Z:.0f})")
        a.move_xyz(x0, y0, HOVER_Z, tool=TOOL_DEG)

        if do_roll:
            out["stage"] = "roll"
            if roll_sign is not None:
                a.roll_sign = float(roll_sign)
            before = a.joints()["wrist_roll"]
            a.roll(float(ang))
            after = a.joints()["wrist_roll"]
            out["roll"] = {"from": round(before, 1), "to": round(after, 1),
                           "sign": a.roll_sign, "yaw": ang}
            if verbose:
                print(f"  ③ 转腕对齐 {ang:.0f}° → wrist_roll "
                      f"{before:+.1f}° → {after:+.1f}°（sign={a.roll_sign:+.0f}）")

        # 转完再算偏移点：方向取夹爪两指连线（用实际关节）
        j = a.joints()
        x, y = grasp_point(x0, y0, ang, pan=j["shoulder_pan"],
                           roll=j["wrist_roll"], sign=a.roll_sign)
        out["x"], out["y"] = round(x, 1), round(y, 1)
        out["stage"] = "offset"
        if verbose:
            print(f"  ④ 沿夹爪连线让开 {off:.0f}mm → ({x:.1f},{y:.1f})")
        a.move_xyz(x, y, HOVER_Z, tool=TOOL_DEG)

        out["stage"] = "descend"
        if verbose:
            print(f"  ⑤ 垂直下降到 {GRASP_Z:.0f}")
        a.move_xyz(x, y, GRASP_Z, tool=TOOL_DEG)

        out["stage"] = "close"
        if verbose:
            print("  ⑥ 合爪")
        g = a.gripper(open=False)
        press = float(g.get("press", 0.0))
        grabbed = press >= HOLD_TOL
        out.update({"press": press, "grabbed": grabbed, "grip": g.get("gripper")})
        if verbose:
            print(f"     夹爪 {g.get('gripper'):.1f}°（指令 {g.get('target'):.1f}°）"
                  f" → 压紧量 {press:+.1f}° → "
                  f"{'✓ 夹到东西了' if grabbed else '⚠ 没夹到'}")
        if not grabbed:
            out.update({"ok": False, "stage": "close",
                        "error": f"没夹到东西（压紧量 {press:+.1f}°）"})
            return out

        out["stage"] = "lift"
        if verbose:
            print(f"  ⑦ 抬起 {LIFT_Z - GRASP_Z:.0f}mm 到 {LIFT_Z:.0f}"
                  f"（夹持角保持 {close_deg:.1f}°）")
        a.move_xyz(x, y, LIFT_Z, grip=close_deg, tool=TOOL_DEG)

        out.update({"ok": True, "stage": "done", "tcp": a.tcp(),
                    "joints": a.joints(),
                    "elapsed_s": round(time.time() - t0, 1)})
        out["last_grasp"] = _save_last_grasp(color, ang, a.joints()["wrist_roll"],
                                             grasped=bool(grabbed), press=press)
        if verbose:
            print(f"  完成，用时 {out['elapsed_s']}s；TCP "
                  f"({out['tcp'][0]:.0f},{out['tcp'][1]:.0f},{out['tcp'][2]:.0f})")
        return out


# --------------------------------------------------------------------------- #
# 第三步：读档 → 放到目标块上
# --------------------------------------------------------------------------- #
def step_place(cfg: dict, color: str, *, move: bool, verbose: bool = True,
               roll_sign: float | None = None, no_roll: bool = False,
               session=None) -> dict:
    t0 = time.time()
    out: dict = {"ok": False, "color": color, "stage": "start"}

    scene = load_scene()
    obj = _target(scene, color, out)
    if obj is None:
        return out

    x0, y0 = float(obj["X"]), float(obj["Y"])
    ang = obj.get("angle")
    do_roll = (ang is not None) and (not no_roll)
    off = grasp_offset_mm()
    px, py = grasp_point(x0, y0, ang)
    out.update({"x": round(px, 1), "y": round(py, 1),
                "x_center": x0, "y_center": y0, "offset_mm": off,
                "angle": ang, "place_z": PLACE_Z, "scene_ts": scene.get("ts")})

    plan = [f"到目标块心上方 ({x0:.1f},{y0:.1f})"]
    if do_roll:
        plan.append(f"转腕对齐 {ang:.0f}°")
    plan += [f"沿夹爪连线让开 {off:.0f}mm → ({px:.1f},{py:.1f})",
             f"下降到 {PLACE_Z:.0f}",
             "张开夹爪",
             f"沿夹爪连线再往外退 {GRASP_NORMAL:.0f}mm",
             f"上升到 {LIFT_Z:.0f}"]
    out["plan"] = plan
    _print_plan(verbose, scene, color,
                f"  目标 {color}: 块心({x0:.1f},{y0:.1f}) 角度 {ang}°  "
                f"放置高度 {PLACE_Z:.0f}mm", plan)

    if not move:
        out.update({"ok": True, "stage": "dry_run"})
        return out

    close_deg = _close_deg(cfg)
    own = session is None
    with (Atoms() if own else nullcontext(session)) as a:
        if not self_check_grip(a, verbose):
            out.update({"ok": False, "stage": "check",
                        "error": "手里没夹着东西（夹爪读数接近闭合值）"})
            return out

        cur = a.tcp()
        cur_x, cur_y, cur_z = float(cur[0]), float(cur[1]), float(cur[2])
        # 抓取阶段已抬到 LIFT_Z；单独跑 place 时才需要补抬
        rise_z = max(cur_z, LIFT_Z)
        out["rise_z"] = round(rise_z, 1)
        n = 0
        if rise_z > cur_z + 1.0:
            n += 1
            out["stage"] = "rise"
            if verbose:
                print(f"  {n} 补抬到 z={rise_z:.0f}")
            a.move_xyz(cur_x, cur_y, rise_z, tool=TOOL_DEG, grip=close_deg)

        n += 1
        out["stage"] = "shift_center"
        if verbose:
            print(f"  {n} 到目标块心上方 ({x0:.1f},{y0:.1f})  z={rise_z:.0f}")
        a.move_xyz(x0, y0, rise_z, tool=TOOL_DEG, grip=close_deg)

        if do_roll:
            out["stage"] = "roll"
            if roll_sign is not None:
                a.roll_sign = float(roll_sign)
            # 块的世界朝向 = pan + sign·wrist_roll；抓取点和放置点的 pan 差很多，
            # 所以先从"当前 pan + 当前腕角"算出块现在朝哪，再补目标差值
            j = a.joints()
            pan_now = float(j["shoulder_pan"])
            cur_roll = float(j["wrist_roll"])
            cur_yaw = pan_now + a.roll_sign * cur_roll
            delta = float(ang) - cur_yaw
            target_roll = cur_roll + a.roll_sign * delta
            # 方块 90° 等价：选离"抓取时那个腕角"最近的一个，少转一点
            init_roll = (scene.get("last_grasp") or {}).get("wrist_roll")
            if init_roll is not None:
                cands = [target_roll + k * 90.0 for k in range(-4, 5)]
                target_roll = min(cands, key=lambda v: abs(v - float(init_roll)))
            out["roll"] = {"from": round(cur_roll, 1), "to": round(target_roll, 1),
                           "cur_yaw": round(cur_yaw, 1), "delta": round(delta, 1),
                           "pan": round(pan_now, 1), "dst_angle": ang,
                           "mode": "yaw_delta"}
            n += 1
            if verbose:
                print(f"  {n} 转腕：当前朝向 {cur_yaw:+.1f}°"
                      f"（pan {pan_now:+.1f} {a.roll_sign:+.0f}×腕 {cur_roll:+.1f}）"
                      f" → 目标 {ang:.1f}° → 腕 {cur_roll:+.1f}° → {target_roll:+.1f}°"
                      f"（转 {target_roll - cur_roll:+.1f}°）")
            a.roll_deg(target_roll, nearest_to=init_roll)

        j = a.joints()
        nx, ny = jaw_line_dir(j["shoulder_pan"], j["wrist_roll"], a.roll_sign)
        x, y = x0 + off * nx, y0 + off * ny
        # 后退 = 沿夹爪连线继续往外退
        rx, ry = x0 + (off + GRASP_NORMAL) * nx, y0 + (off + GRASP_NORMAL) * ny
        out.update({"x": round(x, 1), "y": round(y, 1),
                    "retreat": [round(rx, 1), round(ry, 1)]})

        n += 1
        out["stage"] = "shift_offset"
        if verbose:
            print(f"  {n} 沿夹爪连线让开 {off:.0f}mm → ({x:.1f},{y:.1f})")
        a.move_xyz(x, y, rise_z, tool=TOOL_DEG, grip=close_deg)

        n += 1
        out["stage"] = "descend"
        if verbose:
            print(f"  {n} 下降到 ({x:.1f},{y:.1f},{PLACE_Z:.0f})")
        a.move_xyz(x, y, PLACE_Z, tool=TOOL_DEG, grip=close_deg)

        n += 1
        out["stage"] = "open"
        if verbose:
            print(f"  {n} 张开夹爪")
        g = a.gripper(open=True)
        out["grip"] = g.get("gripper")

        n += 1
        out["stage"] = "retreat"
        if verbose:
            print(f"  {n} 沿夹爪连线再往外退 {GRASP_NORMAL:.0f}mm → "
                  f"({rx:.1f},{ry:.1f})")
        a.move_xyz(rx, ry, PLACE_Z, tool=TOOL_DEG)

        n += 1
        out["stage"] = "rise_again"
        if verbose:
            print(f"  {n} 上升到 z={rise_z:.0f}")
        a.move_xyz(rx, ry, rise_z, tool=TOOL_DEG)

        out.update({"ok": True, "stage": "done", "tcp": a.tcp(),
                    "joints": a.joints(),
                    "elapsed_s": round(time.time() - t0, 1)})
        if verbose:
            print(f"  完成，用时 {out['elapsed_s']}s；TCP "
                  f"({out['tcp'][0]:.0f},{out['tcp'][1]:.0f},{out['tcp'][2]:.0f})")
        return out



# --------------------------------------------------------------------------- #
# 第四步：放置结果判定（VLM 先判，CV 兜底，不一致听 CV）
# --------------------------------------------------------------------------- #
def step_check(cfg: dict, src: str, dst: str, *, verbose: bool = True,
               home_first: bool = True, timeout: int | None = None,
               release_on_success: bool = True) -> dict:
    """归位 → 重新 look → 判定 → 写 runs/place_check.jsonl。"""
    t0 = time.time()
    scene = load_scene()
    objs = scene.get("objects") or {}
    target = objs.get(dst) or {}
    lg = scene.get("last_grasp") or {}
    ctx = {"src": src, "dst": dst,
           "dst_xy": (target.get("X"), target.get("Y")),
           "dst_angle": target.get("angle"),
           "grasped": lg.get("grasped")}
    before_img = scene.get("image")          # 放置前那张（look 存的那张）
    if verbose:
        print(f"  === 判定 {src} → {dst} ===")
        if lg:
            print(f"  抓取记录：{lg.get('color')} 角度 {lg.get('angle')}° "
                  f"夹到={lg.get('grasped')}（压紧量 {lg.get('press')}）")

    # 机械臂还压在目标上方，必须让开镜头
    if home_first:
        try:
            with Atoms() as a:
                if verbose:
                    print("  先归位（不然挡住目标）")
                a.home()
        except Exception as exc:
            if verbose:
                print(f"  （归位失败，直接拍：{type(exc).__name__}: {exc}）")

    res = look(cfg)
    if verbose:
        print(format_result(res))
    if not res.ok:
        out = {"final": verify.settings(cfg)["labels"]["unclear"],
               "success": False, "error": res.error, "image": res.image}
        verify.append_log(out)
        return out

    images = [p for p in (before_img, res.image)
              if p and pathlib.Path(p).exists()]
    if len(images) < 2 and verbose:
        print(f"  ⚠ 只有 {len(images)} 张图（缺放置前那张），判定会退化")
    out = verify.judge(cfg, images, ctx, res.objects, verbose=verbose,
                       timeout=timeout)
    out["elapsed_s"] = round(time.time() - t0, 1)
    verify.append_log(out)
    if out.get("success") and release_on_success:
        try:
            with Atoms() as a:
                a.arm.release_torque()
            if verbose:
                print("  任务结束：已松开力矩（机械臂会自然下垂）")
        except Exception as exc:
            if verbose:
                print(f"  ⚠ 松力矩失败：{exc}")
    if verbose:
        print(f"  用时 {out['elapsed_s']}s，已记入 {verify.LOG_FILE}")
    return out


# --------------------------------------------------------------------------- #
def _close_deg(cfg: dict) -> float:
    return float((cfg.get("agent", {}) or {}).get("grasp_close_deg", CLOSE_DEG))


def self_check_grip(a, verbose: bool = True) -> bool:
    """粗略确认手里有块：夹爪读数明显大于夹持角。"""
    try:
        g = float(a.joints()["gripper"])
    except Exception:
        return True                      # 读不到就别拦
    ok = g > CLOSE_DEG + 1.0
    if verbose:
        print(f"  手里夹爪读数 {g:.1f}° → {'有块' if ok else '⚠ 像空手'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.agent_loop",
                                 description="三步：look 存档 → 抓取 → 放置")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--step", choices=("both", "look", "grasp", "place", "check"),
                    default="both")
    ap.add_argument("--grasp-offset", type=float, default=None,
                    help="夹取点沿连线让开多少 mm（默认 22）")
    ap.add_argument("--roll-sign", type=float, default=None,
                    help="转腕符号，默认读 config（-1）；方向反了试 1")
    ap.add_argument("--no-roll", action="store_true", help="不做转腕对齐")
    ap.add_argument("--no-look-home", action="store_true", help="look 之前不归位")
    ap.add_argument("--color", default="red", help="要抓的块")
    ap.add_argument("--to", default="yellow",
                    help="放到哪块上（默认 yellow；给了它 --move 就跑完 look→抓→放）")
    ap.add_argument("--move", action="store_true", help="真的动，否则只打印计划")
    ap.add_argument("--no-home", action="store_true", help="不先归位")
    ap.add_argument("--no-release", action="store_true",
                    help="判定成功后不松开力矩（默认会松）")
    ap.add_argument("--check", action="store_true",
                    help="放置结束后自动判定成功/失败（归位 → look → VLM+CV）")
    ap.add_argument("--json", action="store_true", help="只输出结果 JSON")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    verbose = not args.json
    common = dict(roll_sign=args.roll_sign, no_roll=args.no_roll)

    def emit(res: dict) -> int:
        if args.json:
            print(json.dumps(res, ensure_ascii=False, default=str))
        return 0 if res.get("ok") else 1

    rc = 0
    if args.step in ("both", "look"):
        scene = step_look(cfg, verbose=verbose, home_first=not args.no_look_home)
        rc = 0 if scene.get("ok") else 1

    if args.step in ("both", "grasp") and rc == 0:
        # 只有单独跑 grasp 才归位（both 已由 look 归过）
        need_home = args.step == "grasp" and not args.no_home
        # both + --to + --move：抓和放共用一条连接（断开重连会让夹爪舵机掉线）
        if args.step == "both" and args.to and args.move:
            with Atoms() as sess:
                rc = emit(step_grasp(cfg, args.color, move=True, home_first=False,
                                     verbose=verbose,
                                     offset_mm=args.grasp_offset,
                                     session=sess, **common))
                if rc == 0:
                    if verbose:
                        print("\n  === 放置 ===")
                    rc = emit(step_place(cfg, args.to, move=True,
                                         verbose=verbose, session=sess, **common))
            # 判定必须在 with 外面：里面那条连接还占着 COM24，
            # 判定要重新连一次才好归位让开镜头
            if args.check:
                if verbose:
                    print("\n  === 判定 ===")
                out3 = step_check(cfg, args.color, args.to, verbose=verbose,
                                  release_on_success=not args.no_release)
                rc = 0 if out3.get("success") else 1
        else:
            rc = emit(step_grasp(cfg, args.color, move=args.move,
                                 home_first=need_home, verbose=verbose,
                                 offset_mm=args.grasp_offset, **common))
            if rc == 0 and args.step == "both" and args.to:
                rc = emit(step_place(cfg, args.to, move=False, verbose=verbose,
                                     **common))

    if args.step == "check":
        scene = load_scene()
        lg = (scene.get("last_grasp") or {}).get("color")
        src = args.color if args.color != "red" or lg is None else lg
        dst = args.to or args.color
        rc = emit(step_check(cfg, src, dst, verbose=verbose))
    elif args.step == "place":
        rc = emit(step_place(cfg, args.color, move=args.move, verbose=verbose,
                             **common))
        if rc == 0 and args.check:
            scene = load_scene()
            src = ((scene.get("last_grasp") or {}).get("color")) or args.color
            out2 = step_check(cfg, src, args.color, verbose=verbose)
            rc = 0 if out2.get("success") else 1
    elif args.step == "look" and args.json:
        print(json.dumps(load_scene(), ensure_ascii=False, default=str))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
