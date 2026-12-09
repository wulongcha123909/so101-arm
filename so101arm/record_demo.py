"""人工示范采集（独立程序，不进 teleop）。

场景：**另一台机械臂（主臂）遥操作这台从臂**，本程序只管被动录数据，不发任何运动指令。

录到的内容是后续建树（so101arm.demo_tree）的原料：
  采样  关节 / TCP / 工具轴 / 夹爪     @ --hz
  画面  frames/<采样序号>.jpg          @ --frame-every

关键帧和接触时刻**不在录制时标**，录完再后处理。

按键（控制台）：
  空格   开始 / 暂停录制
  Q      结束并保存

用法：
    python -m so101arm.record_demo --label "红块->黄块"
    python -m so101arm.record_demo --mock --auto-start --auto-stop 4   # 自测
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .demo_recorder import Recorder

CONFIG = Path("config.json")


# --------------------------------------------------------------------------- #
def _load_cfg(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _tcp_helper(cfg: dict):
    """返回 (joints → tcp, joints → 工具轴角)，和 teleop 显示一致。"""
    try:
        from .kinematics import _load_calibration, predict_physical
    except Exception:
        return None
    p, z_scale = _load_calibration()
    zf = (cfg.get("agent") or {}).get("z_fix") or {}
    z_a = float(zf.get("a", 1.0) or 1.0)
    z_b = float(zf.get("b", 0.0) or 0.0)

    def tcp_of(j: dict) -> tuple[float, float, float]:
        import numpy as np

        q = np.array([[j["shoulder_pan"], j["shoulder_lift"],
                       j["elbow_flex"], j["wrist_flex"]]], float)
        x, y, z = predict_physical(p, q)[0]
        return float(x), float(y), z_a * float(z) * z_scale + z_b

    def tool_of(j: dict) -> float:
        t1 = math.radians(90.0 - j["shoulder_lift"]) + p[5]
        t2 = math.radians(90.0 - j["elbow_flex"]) + p[6]
        t3 = math.radians(-j["wrist_flex"]) + p[7]
        return math.degrees(t1 + t2 + t3)

    return tcp_of, tool_of


class MirrorSession:
    """主臂 SO101Leader → 从臂 SO101Follower，逐帧镜像并供采集。"""

    def __init__(self, robot_cfg: dict, leader_cfg: dict):
        self.robot_cfg = robot_cfg
        self.leader_cfg = leader_cfg
        self.follower = None
        self.leader = None
        self.max_step = float(robot_cfg.get("max_step_deg", 2.5))
        self.err = 0.0

    def __enter__(self) -> "MirrorSession":
        import logging

        # lerobot 每步都打 "goal position magnitude had to be clamped" 的 WARNING，关掉
        logging.getLogger().setLevel(logging.ERROR)
        for name in ("lerobot", "root"):
            logging.getLogger(name).setLevel(logging.ERROR)

        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        rc = self.robot_cfg
        lc = self.leader_cfg
        fcfg = SO101FollowerConfig(
            port=str(rc.get("port", "COM24")),
            id=str(rc.get("id", "follower")),
            disable_torque_on_disconnect=bool(rc.get("disable_torque_on_disconnect", False)),
            # 限幅由我们自己按度做（见 step），不用 lerobot 的 relative clamp：
            # 那个每步都打 WARNING，而且一旦落后就一直被夹住，永远追不上
            max_relative_target=None,
        )
        lcfg = SO101LeaderConfig(port=str(lc["port"]), id=str(lc.get("id", "leader")))
        print(f"  主臂 {lc['port']} / id={lc.get('id')}   从臂 {rc.get('port')} / id={rc.get('id')}")
        self.follower = SO101Follower(fcfg)
        self.follower.connect()
        self.leader = SO101Leader(lcfg)
        self.leader.connect()
        return self

    def _read_follower(self) -> dict:
        obs = self.follower.get_observation()
        return {k[:-4]: float(v) for k, v in obs.items() if k.endswith(".pos")}

    def step(self) -> dict:
        """读主臂 → 原样下发从臂 → 返回从臂实际观测（和 lerobot-teleoperate 一致）。"""
        action = self.leader.get_action()
        cur = self._read_follower()
        self.follower.send_action(action)          # 不做任何限幅
        self.err = max((abs(float(action.get(f"{k}.pos", cur[k])) - cur[k])
                        for k in cur), default=0.0)
        return cur

    def __exit__(self, *a):
        for name in ("leader", "follower"):
            obj = getattr(self, name, None)
            try:
                obj and obj.disconnect()
            except Exception as exc:
                print(f"  ⚠ 断开 {name} 失败：{exc}")


def _list_serial_ports() -> list[str]:
    try:
        from lerobot.motors import motors_bus as mb  # 只是为了 import 成功

        _ = mb
    except Exception:
        pass
    try:
        from serial.tools import list_ports

        return [p.device for p in list_ports.comports()]
    except Exception:
        return []


class MockArm:
    """不接硬件时的替身：关节随时间画正弦，用来验证采集流程。"""

    def __init__(self):
        self.t0 = time.time()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def joints(self) -> dict:
        t = time.time() - self.t0
        return {"shoulder_pan": 20.0 * math.sin(0.7 * t),
                "shoulder_lift": -20.0 + 15.0 * math.sin(0.9 * t),
                "elbow_flex": 40.0 + 20.0 * math.sin(1.1 * t),
                "wrist_flex": 70.0 + 10.0 * math.sin(0.5 * t),
                "wrist_roll": 5.0 * math.sin(0.3 * t),
                "gripper": 30.0 + 15.0 * math.sin(1.6 * t)}


def _read(arm) -> tuple[dict, tuple[float, float, float] | None]:
    """同时兼容 Atoms（joints/tcp）和 MockArm（state）。

    返回 (关节字典, TCP 或 None)。
    """
    joints = None
    for name in ("joints", "state"):
        fn = getattr(arm, name, None)
        if callable(fn):
            try:
                joints = fn()
                break
            except Exception:
                continue
    if not joints:
        raise RuntimeError("读不到关节（Atoms 没有 joints()？）")
    tcp = None
    fn = getattr(arm, "tcp", None)
    if callable(fn):
        try:
            tcp = tuple(float(v) for v in fn())
        except Exception:
            tcp = None
    return joints, tcp


def _keys() -> str | None:
    """非阻塞读一个键（Windows）。"""
    try:
        import msvcrt
    except Exception:
        return None
    if not msvcrt.kbhit():
        return None
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):      # 功能键的第二个字节，丢掉
        msvcrt.getwch()
        return None
    return ch.lower()


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.record_demo",
                                 description="被动记录从臂的示范数据（主臂遥操作）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--label", default="", help="这次示范是什么任务")
    ap.add_argument("--hz", type=float, default=20.0, help="采样频率")
    ap.add_argument("--frame-every", type=float, default=0.5, help="每隔几秒存一张图")
    ap.add_argument("--camera", type=int, default=None, help="相机序号（默认读 config）")
    ap.add_argument("--wrist-camera", type=int, default=None,
                    help="腕部相机序号（默认读 config.vision.wrist_camera_index；不给就只录主相机）")
    ap.add_argument("--leader-port", default=None,
                    help="主臂串口（不填就读 config.leader.port；都没有则列出候选）")
    ap.add_argument("--leader-id", default=None, help="主臂标定 id")
    ap.add_argument("--no-mirror", action="store_true",
                    help="不镜像（只被动读从臂，主臂另开程序驱动时用）")
    ap.add_argument("--mock", action="store_true", help="不接硬件，自测用")
    ap.add_argument("--auto-stop", type=float, default=0.0,
                    help="N 秒后自动结束（自测用，正常录不要加）")
    ap.add_argument("--auto-start", action="store_true",
                    help="一开始就录（自测用，正常用空格开始）")
    args = ap.parse_args(argv)

    cfg = _load_cfg(Path(args.config))
    cam_index = args.camera
    if cam_index is None:
        cam_index = int((cfg.get("vision") or {}).get("camera_index", 0))
    wrist_cam_index = args.wrist_camera  # 只有显式传 --wrist-camera 才录腕部（避免默认变慢）
    w = int((cfg.get("vision") or {}).get("width", 640))
    h = int((cfg.get("vision") or {}).get("height", 480))

    # ---- 相机（后台线程读帧，学 LeRobot：只开一次，read_latest 非阻塞）---- #
    from .camera import ThreadedCamera

    cam = None
    cam_wrist = None
    try:
        cam = ThreadedCamera(cam_index, w, h)
    except Exception as exc:
        print(f"  ⚠ 主相机打不开（{type(exc).__name__}: {exc}）→ 只记关节，不存画面")
    if wrist_cam_index is not None and wrist_cam_index != cam_index:
        try:
            cam_wrist = ThreadedCamera(wrist_cam_index, w, h)
        except Exception as exc:
            print(f"  ⚠ 腕部相机打不开（{type(exc).__name__}: {exc}）→ 只录主相机")

    # ---- 机械臂 ---- #
    mirror = False
    if args.mock:
        print("  [mock] 不接硬件")
        arm = MockArm().__enter__()
    else:
        lc = dict((cfg.get("leader") or {}))
        if args.leader_port:
            lc["port"] = args.leader_port
        if args.leader_id:
            lc["id"] = args.leader_id
        mirror = (not args.no_mirror) and bool(lc.get("port"))
        if mirror:
            print("  连接主臂 + 从臂（镜像遥操作；按空格后才开始跟随）…")
            arm = MirrorSession(cfg.get("robot") or {}, lc).__enter__()
        else:
            if not args.no_mirror:
                ports = _list_serial_ports()
                print("  ⚠ 没配置主臂端口（config.leader.port），先按\"只被动读从臂\"跑")
                if ports:
                    print("    可用串口：" + ", ".join(ports))
                print("    要镜像遥操作：--leader-port COMxx --leader-id <主臂标定id>")
            from .atoms import Atoms

            print("  连接从臂（只读）…")
            arm = Atoms().__enter__()

    tcp_of = tool_of = None
    helper = _tcp_helper(cfg)
    if helper:
        tcp_of, tool_of = helper

    rec = Recorder(cfg, label=args.label)
    if args.auto_start:
        print(f"  ▶ 自动开始录制 → {rec.start()}")
    print("\n  按键：空格 开始/暂停    Q 结束\n")

    period = 1.0 / max(1.0, args.hz)
    next_t = time.time()
    next_frame = 0.0
    t_start = time.time()
    paused = not args.auto_start

    try:
        while True:
            now = time.time()
            if args.auto_stop and (now - t_start) >= args.auto_stop:
                print(f"\n  --auto-stop {args.auto_stop}s 到了，结束")
                break
            key = _keys()
            if key == "q":
                break
            if key == " ":
                if not rec.active:
                    print(f"\n  ▶ 开始录制 → {rec.start()}")
                    paused = False
                    next_frame = now
                else:
                    paused = not paused
                    print(f"\n  {'⏸ 暂停' if paused else '▶ 继续'}")

            if rec.active and not paused:
                try:
                    if mirror and rec.active and not paused:
                        j = arm.step()          # 读主臂 → 驱动从臂 → 回从臂观测
                        tcp_arm = None
                    else:
                        j, tcp_arm = _read(arm)  # 没开始录制就只看不动
                except Exception as exc:
                    print(f"  ⚠ 读状态失败：{exc}")
                    time.sleep(period)
                    continue
                if tcp_arm is not None:
                    tcp = tcp_arm
                else:
                    tcp = tcp_of(j) if tcp_of else (0.0, 0.0, 0.0)
                tool = tool_of(j) if tool_of else None
                idx = rec.sample(j, tcp, tool)
                if cam is not None and now >= next_frame:
                    f = cam.read_latest()
                    if f is not None:
                        try:
                            rec.frame(f, idx)
                        except Exception:
                            pass
                    if cam_wrist is not None:
                        fw = cam_wrist.read_latest()
                        if fw is not None:
                            try:
                                rec.frame_wrist(fw, idx)
                            except Exception:
                                pass
                    next_frame = now + max(0.05, args.frame_every)
                if rec.n % 25 == 0:
                    g = j.get("gripper", 0.0)
                    err = getattr(arm, "err", 0.0) if mirror else 0.0
                    extra = f"  跟随误差 {err:4.1f}°" if mirror else ""
                    print(f"\r  {rec.status()}  夹爪 {g:5.1f}°  TCP "
                          f"({tcp[0]:5.1f},{tcp[1]:5.1f},{tcp[2]:5.1f}){extra}",
                          end="", flush=True)

            next_t += period
            sleep = next_t - time.time()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.time()
    except KeyboardInterrupt:
        print("\n  收到 Ctrl-C，收尾…")
    finally:
        summary = rec.stop() if rec.active else {"samples": 0}
        try:
            cam and cam.close()
        except Exception:
            pass
        try:
            cam_wrist and cam_wrist.close()
        except Exception:
            pass
        try:
            arm.__exit__(None, None, None)
        except Exception:
            pass

    print(f"  模式：{'主臂镜像' if mirror else '只读从臂'}")
    print(f"\n  采样 {summary.get('samples', 0)} 条  "
          f"画面 {summary.get('frames', 0)} 张  "
          f"事件 {summary.get('events', 0)} 个")
    if summary.get("dir"):
        print(f"  → {summary['dir']}")
        print(f"  下一步：& $py -m so101arm.demo_tree {summary['dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
