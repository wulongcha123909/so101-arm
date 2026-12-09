"""最基础的遥操作：完全照 lerobot 的 teleoperate 循环来，不做任何加工。

    action = leader.get_action()
    follower.send_action(action)

附带的只是"打印每帧的主臂目标 vs 从臂实测"，方便看它到底跟没跟。

用法：
    python -m so101arm.teleop_basic              # 一直跑到 Ctrl-C
    python -m so101arm.teleop_basic --seconds 8 --fps 30
    python -m so101arm.teleop_basic --dry       # 只打印，不下发
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

CONFIG = Path("config.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.teleop_basic")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = 一直跑")
    ap.add_argument("--dry", action="store_true", help="只打印，不下发")
    ap.add_argument("--leader-port", default=None)
    ap.add_argument("--leader-id", default=None)
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rc = dict(cfg.get("robot") or {})
    lc = dict(cfg.get("leader") or {})
    if args.leader_port:
        lc["port"] = args.leader_port
    if args.leader_id:
        lc["id"] = args.leader_id
    if not lc.get("port"):
        print("没有主臂端口：先配 config.leader.port，或用 --leader-port COMxx")
        return 2

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    print(f"  主臂 {lc['port']}/{lc.get('id')}   从臂 {rc.get('port')}/{rc.get('id')}")
    follower = SO101Follower(SO101FollowerConfig(
        port=rc["port"], id=rc["id"],
        disable_torque_on_disconnect=False,
        max_relative_target=None))
    follower.connect()
    leader = SO101Leader(SO101LeaderConfig(port=lc["port"], id=lc.get("id")))
    leader.connect()

    joints = list(follower.bus.motors)
    print(f"  关节: {joints}")
    try:
        tq = {m: follower.bus.read("Torque_Enable", m) for m in joints}
        print(f"  Torque_Enable: {tq}")
    except Exception as exc:
        print(f"  （读力矩失败：{exc}）")

    period = 1.0 / max(1.0, args.fps)
    t0 = time.perf_counter()
    n = 0
    try:
        while True:
            loop_t = time.perf_counter()
            action = leader.get_action()              # 主臂
            if not args.dry:
                follower.send_action(action)          # ← 就是这一行
            obs = follower.get_observation()          # 从臂实测
            present = {k[:-4]: v for k, v in obs.items() if k.endswith(".pos")}
            n += 1
            if n % 15 == 0:
                err = max(abs(action[f"{j}.pos"] - present.get(j, 0.0)) for j in joints)
                print(f"\r  #{n:4d}  最大跟随误差 {err:6.1f}°   "
                      + "  ".join(f"{j[:9]}={present.get(j, 0):+6.1f}" for j in joints[:3]),
                      end="", flush=True)
            if args.seconds and (time.perf_counter() - t0) >= args.seconds:
                print("\n  到时结束")
                break
            sleep = period - (time.perf_counter() - loop_t)
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        print("\n  Ctrl-C 结束")
    finally:
        for name, obj in (("leader", leader), ("follower", follower)):
            try:
                obj.disconnect()
            except Exception as exc:
                print(f"  ⚠ 断开 {name}：{exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
