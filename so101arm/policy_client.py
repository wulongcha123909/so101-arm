"""臂客户端：跑在 lerobot 环境（Python 3.12），连机械臂 + 相机，把观测发给策略服务。

和 policy_groot --serve 配对（策略服务跑在 gr00t 环境 / Python 3.10）。

为什么拆两个进程：gr00t 只支持 Python 3.10，你的 lerobot 0.5.1 只支持 Python >=3.12，
永远装不进同一个环境。所以用 localhost HTTP 通信。

用法：
    # ① 只测一次往返，不连臂（先确认服务通了）
    python -m so101arm.policy_client --dry

    # ② 真跑（先抬离桌面！）
    python -m so101arm.policy_client --front-cam 1 --wrist-cam 0 --steps 150
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from urllib import request as urlreq

import numpy as np

from .policy_groot import (JOINT_ORDER, DEFAULT_INSTRUCTION, clamp_action,
                           diagnose_action)

# 每步最多动多少度（相对上一姿态），防止模型第一帧出大动作甩臂
MAX_STEP_DEG = 3.0


def _encode(frame) -> str:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


def _grab(index: int):
    from .camera import Camera

    with Camera(index) as cam:
        return cam.grab(warmup=3)


def call_policy(server: str, front, wrist, state, instruction: str) -> dict:
    payload = {"front": _encode(front), "wrist": _encode(wrist),
               "state": [float(x) for x in state], "instruction": instruction}
    data = json.dumps(payload).encode("utf-8")
    req = urlreq.Request(server + "/act", data=data,
                         headers={"Content-Type": "application/json"})
    with urlreq.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _limit_step(cur: dict, target: dict, max_delta: float = MAX_STEP_DEG) -> dict:
    """相对当前姿态限步长，起步不冲击。"""
    out = {}
    for k in JOINT_ORDER:
        d = float(target.get(k, cur.get(k, 0.0))) - float(cur.get(k, 0.0))
        out[k] = float(cur.get(k, 0.0)) + max(-max_delta, min(max_delta, d))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.policy_client",
                                 description="GR00T 策略的臂客户端（lerobot 环境）")
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--front-cam", type=int, default=None)
    ap.add_argument("--wrist-cam", type=int, default=None)
    ap.add_argument("--instruction", default="")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--replan-every", type=int, default=16)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--dry", action="store_true", help="测一次往返，不连臂")
    args = ap.parse_args(argv)

    try:
        cfg = json.loads(open("config.json", encoding="utf-8").read())
    except Exception:
        cfg = {}
    vis = cfg.get("vision", {})
    front_cam = args.front_cam if args.front_cam is not None else int(vis.get("camera_index", 0))
    wrist_cam = args.wrist_cam if args.wrist_cam is not None else int(vis.get("wrist_camera_index", 2))
    instruction = args.instruction or DEFAULT_INSTRUCTION

    if args.dry:
        print(f"[client] 测一次往返：{args.server}/act")
        front = _grab(front_cam)
        wrist = _grab(wrist_cam)
        state = np.zeros(len(JOINT_ORDER), np.float32)
        t0 = time.time()
        res = call_policy(args.server, front, wrist, state, instruction)
        dt = time.time() - t0
        if not res.get("ok"):
            print(f"[client] 失败：{res.get('error')}")
            return 1
        chunk = np.asarray(res["action"], np.float32)
        print(f"[client] 往返 {dt:.1f}s，动作形状 {chunk.shape}")
        diagnose_action(chunk, "raw")
        return 0

    from .atoms import Atoms

    with Atoms() as a:
        print("[client] 机械臂已连接。确认臂抬离桌面，3 秒后开始…")
        time.sleep(3.0)
        for t in range(args.steps):
            # 分时抓两路（本项目同一进程不能同时开两个 DSHOW 相机）
            front = _grab(front_cam)
            wrist = front if wrist_cam == front_cam else _grab(wrist_cam)
            j = a.joints()
            state = np.array([float(j[k]) for k in JOINT_ORDER], np.float32)

            res = call_policy(args.server, front, wrist, state, instruction)
            if not res.get("ok"):
                print(f"[client] 策略失败：{res.get('error')}")
                continue
            chunk = clamp_action(np.asarray(res["action"], np.float32))

            cur = j
            for row in chunk[:args.replan_every]:
                target = {name: float(row[i]) for i, name in enumerate(JOINT_ORDER)}
                limited = _limit_step(cur, target)
                a.drv.send_raw(limited)
                cur = limited
                time.sleep(1.0 / args.hz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
