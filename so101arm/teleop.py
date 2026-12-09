"""实时画面 + 键盘/鼠标遥操作。

界面：
  ┌────────────────────────────────┐
  │        相机实时画面             │  ← 点一下：机械臂走到那个桌面点
  │   青色虚线 = 可用区域            │     点中的位置会画一个十字
  └────────────────────────────────┘
  状态栏：TCP / 关节 / 命令高度 / 朝向 / 夹爪 / 最后一条消息

键盘：
  W / ↑ 抬高 5mm     S / ↓ 降低 5mm
  A/D    X ∓5mm      Q/E    Y ∓5mm
  [ ]    腕俯仰 ∓5°   , .    夹爪旋转 ∓10°
  空格   夹爪开/合     H      归位
  ESC    退出（保持位置，不断电）

用法：
    python -m so101arm.teleop            # 真机
    python -m so101arm.teleop --mock     # 不接机械臂，只验证界面和点击
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import time
import tkinter as tk
import traceback
from tkinter import scrolledtext
from pathlib import Path

import numpy as np

from .atoms import Atoms
from .board_frame import apply_board_fix, describe as board_fix_desc
from . import verify as _verify
from .camera import Camera
from .skills import look
from .table_plane import in_polygon, pixel_to_plane, project_point, viewable_polygon

PLANE_FILE = Path("runs/calib/table_plane.json")
SAMPLES_FILE = Path("runs/height_samples.jsonl")    # q 键记录的高度样本
DISPLAY_W, DISPLAY_H = 640, 480
THUMB_W, THUMB_H = 420, 300
REF_IMG = Path("runs/ref/before.jpg")      # E 记的参考画面
AFTER_IMG = Path("runs/ref/after.jpg")      # L 判定时现拍的


class MockAtoms:
    """--mock 用：接口和 Atoms 一样，只记账不动硬件。"""

    def __init__(self):
        self.cur = {"shoulder_pan": 0.0, "shoulder_lift": -10.0, "elbow_flex": 20.0,
                    "wrist_flex": 79.0, "wrist_roll": 0.0, "gripper": 45.0}
        self.tcp_xyz = (30.0, 60.0, 60.0)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def joints(self):
        return dict(self.cur)

    def tcp(self):
        return self.tcp_xyz

    def move_xyz(self, x, y, z, **k):
        print(f"    [mock] move_xyz({x:.1f}, {y:.1f}, {z:.1f})")
        self.tcp_xyz = (float(x), float(y), float(z))
        time.sleep(0.2)

    def wrist(self, flex, **k):
        print(f"    [mock] wrist({flex:.1f})")
        self.cur["wrist_flex"] = float(flex)

    def roll(self, yaw, **k):
        print(f"    [mock] roll({yaw:.1f})")
        self.cur["wrist_roll"] = float(yaw)

    def gripper(self, open=None, deg=None):
        print(f"    [mock] gripper(open={open})")
        self.cur["gripper"] = 45.0 if open else 13.0
        return {"gripper": self.cur["gripper"]}

    def home(self, **k):
        print("    [mock] home()")
        self.cur.update({"shoulder_pan": 0.1, "shoulder_lift": -98.4,
                         "elbow_flex": 93.4, "wrist_flex": 67.5, "wrist_roll": 3.9})


class Worker(threading.Thread):
    """独占串口的线程：界面只往队列里塞命令。连不上会一直重试。"""

    def __init__(self, state: dict, mock: bool = False, raw: bool = False):
        super().__init__(daemon=True)
        self.q: queue.Queue = queue.Queue()
        self.state = state
        self.stop = False
        self.mock = mock
        self.raw = raw
        self.conn = None

    def submit(self, fn) -> None:
        self.q.put(fn)

    def run(self) -> None:
        while not self.stop:
            maker = MockAtoms if self.mock else Atoms
            try:
                with maker() as a:
                    if self.raw and hasattr(a, "set_z_fix"):
                        a.set_z_fix(1.0, 0.0)
                    self.conn = a
                    self.state["connected"] = True
                    self.state["msg"] = "已连接" if not self.mock else "mock 模式"
                    self._sync(a)
                    while not self.stop:
                        try:
                            fn = self.q.get(timeout=0.4)
                        except queue.Empty:
                            self._sync(a)
                            continue
                        try:
                            fn(a)
                            self.state["msg"] = "ok"
                        except Exception as exc:
                            self.state["msg"] = f"动作失败：{type(exc).__name__}: {exc}"
                            traceback.print_exc()
                        self._sync(a)
            except Exception as exc:
                self.state["connected"] = False
                self.state["msg"] = f"连接机械臂失败（2 秒后重试）：{exc}"
                time.sleep(2.0)
            if self.mock and not self.state.get("connected"):
                time.sleep(0.2)

    def _sync(self, a) -> None:
        try:
            self.state["joints"] = a.joints()
            self.state["tcp"] = a.tcp()
        except Exception as exc:
            self.state["msg"] = f"读状态失败：{exc}"


class App:
    def __init__(self, args):
        self.args = args
        self.state: dict = {"joints": None, "tcp": None, "msg": "启动中…",
                            "connected": None}
        self.worker = Worker(self.state, mock=args.mock, raw=getattr(args, "raw", False))
        self.worker.start()

        self.cal = (json.loads(PLANE_FILE.read_text(encoding="utf-8"))
                    if PLANE_FILE.exists() else None)
        try:
            self.poly = viewable_polygon(self.cal) if self.cal else []
        except Exception:
            self.poly = []

        self.z = 60.0
        self.yaw = 90.0
        self.grip_open = True
        self.cam_w, self.cam_h = args.camera_w, args.camera_h
        self.photo = None
        self.mark: tuple[int, int] | None = None
        self.last_click: dict | None = None              # 上一次点击的原始换算结果
        self.cmd_xy: tuple[float, float] | None = None   # 最近一次命令的 XY
        self.vertical = True             # 保持夹爪垂直桌面
        self.n_rec = 0
        try:
            from .kinematics import _load_calibration

            self.p, _ = _load_calibration()
        except Exception:
            self.p = None
        if SAMPLES_FILE.exists():
            self.n_rec = sum(1 for _ in SAMPLES_FILE.open(encoding="utf-8"))

        self.root = tk.Tk()
        self.root.title("SO-101 遥操作（点画面移动）")
        self.banner = tk.Label(self.root, anchor="w", font=("Consolas", 10, "bold"),
                               bg="#ffd9d9", fg="#a00", text="正在连接机械臂…")
        self.banner.grid(row=0, column=0, columnspan=2, sticky="we")

        left = tk.Frame(self.root)
        left.grid(row=1, column=0, sticky="nw")
        self.canvas = tk.Canvas(left, width=DISPLAY_W, height=DISPLAY_H,
                                bg="#111", highlightthickness=0)
        self.canvas.pack()

        right = tk.Frame(self.root)
        right.grid(row=1, column=1, sticky="nsew")
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)

        self.thumb = tk.Label(right, text="（按 E 判定一次）", bg="#dddddd",
                              width=THUMB_W, height=13)
        self.thumb.pack(fill="x", padx=6, pady=(4, 2))
        self.l_head = tk.Label(right, text="发给模型的画面", anchor="w",
                               font=("Consolas", 9), bg="#f0f0f0")
        self.l_head.pack(fill="x", padx=6)
        self.t_prompt = self._pane(right, "提示词（原样发给模型）", 9)
        self.t_raw = self._pane(right, "模型原始返回", 7)
        self.t_parsed = self._pane(right, "解析结果 / CV 判定", 6)

        self.status = tk.Label(self.root, anchor="w", justify="left",
                               font=("Consolas", 10), bg="#f4f4f4")
        self.status.grid(row=2, column=0, columnspan=2, sticky="we")
        tk.Label(self.root, anchor="w", justify="left", font=("Consolas", 9),
                 bg="#e9e9e9",
                 text="W/S 高度  A/D X  I/K Y  [ ] 腕俯仰  , . 夹爪转向  "
                      "空格 夹爪  E look  F 判定  Q 高度  V 垂直  H 归位  ESC 退出  |  点画面 = 走到那一点"
                 ).grid(row=3, column=0, columnspan=2, sticky="we")


        self.cam = Camera(args.camera, args.camera_w, args.camera_h)
        self.canvas.bind("<Button-1>", self.on_click)
        self.root.bind("<Key>", self.on_key)
        self.canvas.focus_set()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.after(50, self.tick)

    def _pane(self, parent, title: str, height: int):
        """右侧的滚动文本栏。"""
        tk.Label(parent, text=title, anchor="w", font=("Consolas", 9),
                 bg="#f0f0f0").pack(fill="x", padx=6, pady=(6, 0))
        t = scrolledtext.ScrolledText(parent, height=height, wrap="word",
                                      font=("Consolas", 9))
        t.pack(fill="both", expand=True, padx=6, pady=(0, 4))
        return t

    @staticmethod
    def _fill(widget, text: str) -> None:
        widget.delete("1.0", "end")
        widget.insert("1.0", text)

    # ---------------- 画面 ---------------- #
    def tick(self) -> None:
        from PIL import Image, ImageTk

        try:
            frame = self.cam.grab(warmup=2)
        except Exception as exc:
            self.state["msg"] = f"相机失败：{exc}"
            self.root.after(300, self.tick)
            return
        h, w = frame.shape[:2]
        self.cam_w, self.cam_h = w, h        # 真实分辨率，点击换算要用
        img = Image.fromarray(frame[:, :, ::-1])
        if (w, h) != (DISPLAY_W, DISPLAY_H):
            img = img.resize((DISPLAY_W, DISPLAY_H))
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.draw_overlay()
        self.draw_status()
        self.root.after(60, self.tick)

    def draw_overlay(self) -> None:
        sx, sy = DISPLAY_W / self.cam_w, DISPLAY_H / self.cam_h
        if self.poly:
            pts: list[float] = []
            for X, Y in self.poly:
                uv = project_point(self.cal, X, Y)
                if uv:
                    pts += [uv[0] * sx, uv[1] * sy]
            if len(pts) >= 6:
                self.canvas.create_polygon(pts, outline="#00e5ff", width=2,
                                           fill="", dash=(4, 3))
        if self.mark:
            mx, my = self.mark
            self.canvas.create_line(mx - 12, my, mx + 12, my, fill="#ff3b30", width=2)
            self.canvas.create_line(mx, my - 12, mx, my + 12, fill="#ff3b30", width=2)
            self.canvas.create_oval(mx - 4, my - 4, mx + 4, my + 4,
                                    outline="#ff3b30", width=2)
        tcp = self.state.get("tcp")
        fk = f"{tcp[2]:.1f}mm" if tcp else "--"
        self.canvas.create_text(10, 10, anchor="nw", fill="#00ff88",
                                font=("Consolas", 11),
                                text=f"实测高度 {fk}   命令 {self.z:.0f}mm   "
                                     f"朝向={self.yaw:.0f}°  "
                                     f"{'张开' if self.grip_open else '闭合'}  "
                                     f"已记录 {self.n_rec} 条")
        self.canvas.create_text(10, 46, anchor="nw", fill="#9ad",
                                font=("Consolas", 9),
                                text=f"相机修正：{board_fix_desc()}")
        tn = self.tool_now()
        self.canvas.create_text(
            10, 28, anchor="nw",
            fill="#00ff88" if self.vertical else "#ffd400",
            font=("Consolas", 11),
            text=(f"垂直模式 {'开' if self.vertical else '关'}  "
                  f"工具轴 {tn:+.1f}°" if tn is not None else
                  f"垂直模式 {'开' if self.vertical else '关'}"))

    def draw_status(self) -> None:
        tcp = self.state.get("tcp")
        j = self.state.get("joints") or {}
        conn = self.state.get("connected")
        self.banner.config(
            text=("● 已连接" if conn else
                  ("● mock 模式（不动机械臂）" if conn is not None and self.args.mock
                   else f"● 未连接：{self.state.get('msg', '')}")),
            bg="#e6ffe6" if conn else "#ffd9d9",
            fg="#080" if conn else "#a00")
        tcp_txt = (f"({tcp[0]:6.1f},{tcp[1]:6.1f},{tcp[2]:6.1f})" if tcp
                   else "(  --  ,  --  ,  --  )")
        j_txt = ("  ".join(f"{k[:6]}={j.get(k, 0):+6.1f}" for k in
                           ("shoulder_pan", "shoulder_lift", "elbow_flex",
                            "wrist_flex", "wrist_roll", "gripper"))
                 if j else "关节：未读到")
        self.status.config(
            text=f"TCP {tcp_txt}  |  {j_txt}\n"
                 f"实测高度 {tcp_txt.split(',')[-1].strip(' )') if tcp else '--'}   "
                 f"命令高度 Z={self.z:.0f}mm   朝向={self.yaw:.0f}°   "
                 f"夹爪={'张开' if self.grip_open else '闭合'}   "
                 f"相机修正={board_fix_desc()}   "
                 f"|  {self.state.get('msg', '')}")

    # ---------------- 鼠标：点画面 = 走到那一点 ---------------- #
    def on_click(self, event) -> None:
        self.mark = (event.x, event.y)       # 立刻画十字，先给视觉反馈
        try:
            if not self.cal:
                raise RuntimeError("没有 runs/calib/table_plane.json")
            u = event.x * self.cam_w / DISPLAY_W
            v = event.y * self.cam_h / DISPLAY_H
            X, Y, dist = pixel_to_plane(u, v,
                                        np.asarray(self.cal["intrinsics"]["k"]),
                                        np.asarray(self.cal["intrinsics"]["dist"]),
                                        np.asarray(self.cal["rvec"]),
                                        np.asarray(self.cal["tvec"]))
            Xr, Yr = X, Y
            X, Y = self._board_fix_apply(X, Y)
            self.last_click = {"u": u, "v": v, "X_pred": X, "Y_pred": Y,
                               "X_raw": Xr, "Y_raw": Yr}
            inside = in_polygon(X, Y, self.poly) if self.poly else True
            self.state["msg"] = (f"点击 ({u:.0f},{v:.0f})px → 板 ({X:.1f},{Y:.1f}) "
                                 f"{'✅' if inside else '⚠ 区域外'}  高度 Z={self.z:.0f}")
            print(f"[click] px=({u:.0f},{v:.0f}) → board=({X:.1f},{Y:.1f}) "
                  f"dist={dist:.0f} inside={inside}")
            if not inside:
                return
            z = self.z
            self.worker.submit(lambda a: a.move_xyz(X, Y, z, tool=self._tool()))
        except Exception as exc:
            self.state["msg"] = f"点击处理失败：{type(exc).__name__}: {exc}"
            traceback.print_exc()

    # ---------------- 键盘 ---------------- #
    def on_key(self, event) -> None:
        k = event.keysym.lower()
        try:
            if k == "escape":
                self.quit()
            elif k in ("w", "up"):
                self.z = min(self.args.max_z, self.z + 5.0)
                self.move_to_z()
            elif k in ("s", "down"):
                self.z = max(self.args.min_z, self.z - 5.0)
                self.move_to_z()
            elif k in ("a", "left"):
                self.nudge(-5.0, 0.0)
            elif k in ("d", "right"):
                self.nudge(5.0, 0.0)
            elif k == "i":
                self.nudge(0.0, -5.0)
            elif k == "k":
                self.nudge(0.0, 5.0)
            elif k == "q":
                self.record_height()
            elif k == "e":
                self.do_look()
            elif k == "f":
                self.check_two()
            elif k == "v":
                self.vertical = not self.vertical
                self.state["msg"] = ("垂直模式 开（夹爪保持垂直桌面）"
                                     if self.vertical else
                                     "垂直模式 关（保持当前倾角）")
            elif k == "bracketleft":
                self.vertical = False          # 手动调倾角 → 自动退出垂直模式
                self.worker.submit(lambda a: a.wrist(a.joints()["wrist_flex"] - 5.0))
            elif k == "bracketright":
                self.vertical = False
                self.worker.submit(lambda a: a.wrist(a.joints()["wrist_flex"] + 5.0))
            elif k == "comma":
                self.yaw -= 10.0
                self.worker.submit(lambda a: a.roll(self.yaw))
            elif k == "period":
                self.yaw += 10.0
                self.worker.submit(lambda a: a.roll(self.yaw))
            elif k == "space":
                self.grip_open = not self.grip_open
                opening = self.grip_open
                self.worker.submit(lambda a: a.gripper(open=opening))
            elif k == "h":
                self.worker.submit(lambda a: a.home())
        except Exception as exc:
            self.state["msg"] = f"按键处理失败：{exc}"
            traceback.print_exc()

    def _board_fix_apply(self, X: float, Y: float) -> tuple[float, float]:
        """和 look 共用同一个固定修正（board_frame.DX/DY）。"""
        return apply_board_fix(X, Y)

    def _tool(self) -> float | None:
        return -90.0 if self.vertical else None

    def tool_now(self) -> float | None:
        """当前夹爪相对桌面的真实角度（从关节算）。"""
        j = self.state.get("joints")
        if not j or self.p is None:
            return None
        import math as _m

        t1 = _m.radians(90.0 - j["shoulder_lift"]) + self.p[5]
        t2 = _m.radians(90.0 - j["elbow_flex"]) + self.p[6]
        t3 = _m.radians(-j["wrist_flex"]) + self.p[7]
        return _m.degrees(t1 + t2 + t3)

    # ---------------- E / L：两张图交给模型 ---------------- #
    def do_look(self) -> None:
        """E：归位 → 拍一张 → 跑初始 look → 存档；这张同时作为判定基准。"""
        import json as _json

        if getattr(self, "busy_look", False):
            self.state["msg"] = "上一次 look 还没回来…"
            return
        self.busy_look = True
        self.state["msg"] = "归位中，随后拍一张给模型…"
        self._fill(self.t_parsed, "正在归位 → 拍照 → 调用 look …")
        self._fill(self.t_prompt, "（等待）")
        self._fill(self.t_raw, "（等待）")
        self.thumb.config(image="", text="等待 look…")
        try:
            self.worker.submit(lambda a: a.home())
        except Exception as exc:
            self.busy_look = False
            self.state["msg"] = f"归位失败：{exc}"
            return

        def run() -> None:
            t0 = time.time()
            while time.time() - t0 < 12.0:
                if self.state.get("msg") == "ok":
                    break
                time.sleep(0.2)
            time.sleep(0.4)
            try:
                frame = self.cam.grab(warmup=4)
            except Exception as exc:
                self.root.after(0, lambda: self._look_done(None, f"相机失败：{exc}"))
                return
            try:
                from .agent_loop import step_look

                cfg_path = Path("config.json")
                cfg = (_json.loads(cfg_path.read_text(encoding="utf-8"))
                       if cfg_path.exists() else {})
                payload = step_look(cfg, verbose=False, home_first=False,
                                    frame=frame)
            except Exception as exc:
                self.root.after(0, lambda: self._look_done(
                    None, f"{type(exc).__name__}: {exc}"))
                return
            self.root.after(0, lambda: self._look_done(payload, ""))

        threading.Thread(target=run, daemon=True).start()

    def _look_done(self, payload: dict | None, err: str) -> None:
        """填三栏；并把这张图存成判定基准（F 用）。"""
        import shutil

        from PIL import Image, ImageTk

        self.busy_look = False
        if err or not payload:
            self._fill(self.t_parsed, f"look 失败：{err}")
            self.state["msg"] = f"look 失败：{err}"
            return
        self._fill(self.t_prompt, payload.get("prompt") or "（空）")
        self._fill(self.t_raw, payload.get("raw") or "（空）")
        self._fill(self.t_parsed, payload.get("summary") or "（空）")

        src_img = payload.get("image")
        if src_img and Path(src_img).exists():
            REF_IMG.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_img, REF_IMG)
            try:
                Path(str(REF_IMG) + ".json").write_text(
                    json.dumps({"ts": payload.get("ts"), "image": str(REF_IMG),
                                "objects": payload.get("objects") or {}},
                               ensure_ascii=False, indent=1), encoding="utf-8")
            except Exception:
                pass
            try:
                img = Image.open(REF_IMG)
                img.thumbnail((THUMB_W, THUMB_H))
                self.photo_sent = ImageTk.PhotoImage(img)
                self.thumb.config(image=self.photo_sent, text="")
                self.l_head.config(text=f"基准画面（F 判定用）：{REF_IMG}")
            except Exception as exc:
                self.thumb.config(image="", text=f"缩略图失败：{exc}")

        n = len(payload.get("objects") or {})
        self.state["msg"] = (f"look 完成：{n} 个块，已存 scene.json 和基准画面"
                             if payload.get("ok") else
                             f"look 失败：{payload.get('error')}")
        print(f"[look] ok={payload.get('ok')} 块={n} 基准图={REF_IMG}")

    def check_two(self) -> None:
        """F：基准画面 + 现在这张 → 发给模型判定（只问模型）。"""
        import cv2

        if getattr(self, "busy_judge", False):
            self.state["msg"] = "上一次判定还没回来…"
            return
        if not REF_IMG.exists():
            self.state["msg"] = "还没有基准画面，先按 E 跑一次 look"
            self._fill(self.t_parsed,
                       "⚠ 没有基准画面\n先按 E（look）记下初始画面，再按 F 判定")
            self._fill(self.t_prompt, "（未调用模型）")
            self._fill(self.t_raw, "（未调用模型）")
            print("⚠ 没有基准画面，先按 E")
            return
        try:
            frame = self.cam.grab(warmup=2)
        except Exception as exc:
            self.state["msg"] = f"相机失败：{exc}"
            return
        REF_IMG.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(AFTER_IMG), frame)

        cfg_path = Path("config.json")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        s = _verify.settings(cfg)

        ctx = {}
        try:
            meta = json.loads(Path(str(REF_IMG) + ".json").read_text(encoding="utf-8"))
            objs = meta.get("objects") or {}
            colors = list(objs)
            src = "red" if "red" in objs else (colors[0] if colors else None)
            dst = ("yellow" if "yellow" in objs and "yellow" != src
                   else next((c for c in colors if c != src), None))
            ctx = {"src": src or "被搬的方块", "dst": dst or "目标方块",
                   "dst_xy": ((objs.get(dst) or {}).get("X"),
                              (objs.get(dst) or {}).get("Y")) if dst else (None, None),
                   "dst_angle": (objs.get(dst) or {}).get("angle") if dst else None}
        except Exception:
            ctx = {"src": "red", "dst": "yellow",
                   "dst_xy": (None, None), "dst_angle": None}

        prompt = _verify.build_prompt(s, ctx)
        self._fill(self.t_prompt, prompt)
        self._fill(self.t_raw, "等待模型…")
        self._fill(self.t_parsed, "")
        self.thumb.config(image="", text="等待模型…")
        self.l_head.config(text=f"图1（E 的 look）{REF_IMG}  +  图2（刚拍）{AFTER_IMG}")
        self.state["msg"] = "判定中…"
        self.busy_judge = True

        def run() -> None:
            try:
                res = _verify.judge(cfg, [REF_IMG, AFTER_IMG], ctx, None,
                                    verbose=False, use_cv=False)
            except Exception as exc:
                res = {"final": "unclear", "raw": "",
                       "error": f"{type(exc).__name__}: {exc}", "prompt": prompt}
            self.root.after(0, lambda: self.apply_judge(res, cfg))

        threading.Thread(target=run, daemon=True).start()

    def apply_judge(self, res: dict, cfg: dict) -> None:
        """把判定结果填进右边三栏。"""
        from PIL import Image, ImageTk

        self.busy_judge = False
        if res.get("prompt"):
            self._fill(self.t_prompt, res["prompt"])
        self._fill(self.t_raw, res.get("raw") or
                   (res.get("vlm") or {}).get("raw") or "（空）")
        self._fill(self.t_parsed, _verify.format_judge(res))
        imgs = res.get("images") or ([res["image"]] if res.get("image") else [])
        if imgs:
            try:
                img = Image.open(imgs[-1])
                img.thumbnail((THUMB_W, THUMB_H))
                self.photo_sent = ImageTk.PhotoImage(img)
                self.thumb.config(image=self.photo_sent, text="")
                self.l_head.config(text=f"判定用的两张图：{imgs[0]}  +  {imgs[-1]}")
            except Exception as exc:
                self.thumb.config(image="", text=f"缩略图失败：{exc}")
        final = res.get("final", "unclear")
        self.state["msg"] = f"判定：{final}"
        vlm = (res.get("vlm") or {})
        print(f"[judge] {final}  vlm={vlm.get('verdict')}  {vlm.get('error', '')}")

    def record_height(self) -> None:
        """q：把此刻位姿存下来，再让用户输入真实高度，供以后分析 FK 误差。"""
        tcp = self.state.get("tcp")
        joints = self.state.get("joints")
        if not tcp or not joints:
            self.state["msg"] = "还没读到位姿，稍等一下再按 q"
            return
        from tkinter import simpledialog

        fk_z = float(tcp[2])
        real = simpledialog.askfloat(
            "记录真实高度",
            f"实测（正解）高度 = {fk_z:.1f} mm\n"
            f"命令高度      = {self.z:.1f} mm\n\n"
            f"请输入卷尺量到的真实高度（mm）：",
            parent=self.root)
        if real is None:
            self.state["msg"] = "已取消"
            return
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cmd_z": round(self.z, 1),
            "fk_z": round(fk_z, 2),
            "true_z": round(float(real), 1),
            "d_fk": round(float(real) - fk_z, 2),
            "d_cmd": round(float(real) - self.z, 2),
            "tcp": [round(float(v), 1) for v in tcp],
            "joints": {k: round(float(v), 2) for k, v in joints.items()},
        }
        SAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
        with SAMPLES_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.n_rec += 1
        self.state["msg"] = (f"已记录 {self.n_rec} 条：正解 {fk_z:.1f} / "
                             f"真实 {real:.1f} → Δ {real - fk_z:+.1f}mm")
        print(f"[sample] {rec}")

    def move_to_z(self) -> None:
        # 只用"命令过的 XY"；FK 的 XY 带模型误差，用它当目标会越走越偏
        xy = self.cmd_xy or (self.state.get("tcp") or (60.0, 60.0, 0.0))[:2]
        self.cmd_xy = tuple(xy)
        tcp = (xy[0], xy[1], self.z)
        self.state["msg"] = f"高度 → {self.z:.0f}mm"
        self.worker.submit(lambda a: a.move_xyz(tcp[0], tcp[1], self.z,
                                                tool=self._tool()))

    def nudge(self, dx: float, dy: float) -> None:
        base = self.cmd_xy or (self.state.get("tcp") or (60.0, 60.0, 0.0))[:2]
        tcp = (base[0], base[1], self.z)
        self.cmd_xy = (base[0] + dx, base[1] + dy)
        self.state["msg"] = f"平移 ({dx:+.0f},{dy:+.0f})mm"
        self.worker.submit(lambda a: a.move_xyz(tcp[0] + dx, tcp[1] + dy, self.z,
                                                tool=self._tool()))

    def quit(self) -> None:
        self.worker.stop = True
        try:
            self.cam.close()
        except Exception:
            pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.teleop",
                                 description="实时画面 + 键盘/鼠标遥操作")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--camera-w", type=int, default=640)
    ap.add_argument("--camera-h", type=int, default=480)
    ap.add_argument("--min-z", type=float, default=5.0)
    ap.add_argument("--max-z", type=float, default=150.0)
    ap.add_argument("--raw", action="store_true",
                    help="关掉 Z 标定修正，用纯物理模型（对比用）")
    ap.add_argument("--mock", action="store_true",
                    help="不接机械臂，只验证界面和点击换算")
    args = ap.parse_args(argv)
    App(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
