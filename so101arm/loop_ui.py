"""agent_loop 的可视化版本（和 teleop 一样的布局）。

左边：实时画面 + 覆盖层
   · 每个块：圆圈 + 颜色 / 板坐标 / 角度
   · **预计落点**：青十字（放置点）+ 虚线连到目标块
   · 抓取点：黄十字
   · 机械臂当前 TCP：白点（能反投影就画）

右边四栏（和 teleop 一致）
   发给模型的画面（缩略）
   提示词
   模型返回
   解析结果 / 计划

按键：
   L  看一眼（归位 → 拍 → 模型 → 出计划）
   G  抓红块          P  放到黄块上
   F  判定放置结果     R  只重算计划（不动臂）
   ESC 退出

用法：
    python -m so101arm.loop_ui             # 只算不动
    python -m so101arm.loop_ui --move      # 真的动
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import scrolledtext

import numpy as np

from . import agent_loop as AL
from . import verify as V
from .camera import Camera
from .table_plane import project_point

CONFIG = Path("config.json")
PLANE = Path("runs/calib/table_plane.json")
REF_IMG = Path("runs/ref/before.jpg")

VIEW_W, VIEW_H = 640, 480
THUMB_W, THUMB_H = 420, 300


class LoopUI:
    def __init__(self, args):
        self.args = args
        self.cfg = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
        self.cal = (json.loads(PLANE.read_text(encoding="utf-8"))
                    if PLANE.exists() else None)
        self.scene: dict = {}
        self.plan: dict = {}
        self.summary: str = ""          # look 的解析文字，和计划分开放
        self.last_look: dict = {}
        self.busy = False
        self.arm = None                 # 常驻的 Atoms 连接（抓完不断开）
        self.frame = None
        self.photo = None

        self.root = tk.Tk()
        self.root.title("SO-101 agent loop（L 看 / G 抓 / P 放 / F 判定）")
        self.banner = tk.Label(self.root, anchor="w", font=("Consolas", 10, "bold"),
                               bg="#e8f4ff", fg="#036",
                               text="只算不动（加 --move 才真动）" if not args.move
                               else "真机会动！")
        self.banner.grid(row=0, column=0, columnspan=2, sticky="we")

        left = tk.Frame(self.root)
        left.grid(row=1, column=0, sticky="nw")
        self.canvas = tk.Canvas(left, width=VIEW_W, height=VIEW_H, bg="#111",
                                highlightthickness=0)
        self.canvas.pack()

        right = tk.Frame(self.root)
        right.grid(row=1, column=1, sticky="nsew")
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)
        self.thumb = tk.Label(right, text="（按 L 看一次）", bg="#dddddd",
                              width=THUMB_W, height=12)
        self.thumb.pack(fill="x", padx=6, pady=(4, 2))
        self.l_head = tk.Label(right, text="发给模型的画面", anchor="w",
                               font=("Consolas", 9), bg="#f0f0f0")
        self.l_head.pack(fill="x", padx=6)
        self.t_prompt = self._pane(right, "提示词", 7)
        self.t_raw = self._pane(right, "模型返回", 6)
        self.t_parsed = self._pane(right, "解析 / 计划", 7)

        self.status = tk.Label(self.root, anchor="w", font=("Consolas", 10),
                               bg="#f4f4f4", text="按 L 开始")
        self.status.grid(row=2, column=0, columnspan=2, sticky="we")
        tk.Label(self.root, anchor="w", font=("Consolas", 9), bg="#e9e9e9",
                 text="L 看  G 抓红块  P 放黄块  F 判定  R 重算计划  ESC 退出"
                 ).grid(row=3, column=0, columnspan=2, sticky="we")

        self.cam = Camera(args.camera,
                          int((self.cfg.get("vision") or {}).get("width", 640)),
                          int((self.cfg.get("vision") or {}).get("height", 480)))
        self.root.bind("<Key>", self.on_key)
        self.canvas.bind("<Button-1>", lambda e: self.canvas.focus_set())
        self.canvas.focus_set()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.after(60, self.tick)

    # ---------------- 右侧控件 ---------------- #
    def _pane(self, parent, title, height):
        tk.Label(parent, text=title, anchor="w", font=("Consolas", 9),
                 bg="#f0f0f0").pack(fill="x", padx=6, pady=(6, 0))
        t = scrolledtext.ScrolledText(parent, height=height, wrap="word",
                                      font=("Consolas", 9))
        t.pack(fill="both", expand=True, padx=6, pady=(0, 4))
        return t

    @staticmethod
    def _fill(w, text):
        w.delete("1.0", "end")
        w.insert("1.0", text)

    def say(self, msg):
        self.status.config(text=msg)
        print(f"[loop] {msg}")

    # ---------------- 画面 ---------------- #
    def tick(self):
        from PIL import Image, ImageTk

        if self.busy:
            # 有动作在跑：不再抢相机（look 要用同一路），只重画覆盖层
            if self.frame is not None:
                self.canvas.delete("all")
                self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
                self.draw_overlay()
            self.root.after(120, self.tick)
            return
        try:
            self.frame = self.cam.grab(warmup=1)
        except Exception as exc:
            self.say(f"相机失败：{exc}")
            self.root.after(800, self.tick)
            return
        h, w = self.frame.shape[:2]
        img = Image.fromarray(self.frame[:, :, ::-1])
        if (w, h) != (VIEW_W, VIEW_H):
            img = img.resize((VIEW_W, VIEW_H))
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.draw_overlay()
        self.root.after(66, self.tick)

    def _uv(self, X, Y):
        """板坐标 → 画面像素（失败返回 None）。"""
        if not self.cal:
            return None
        uv = project_point(self.cal, float(X), float(Y))
        if uv is None:
            return None
        return uv[0] * VIEW_W / max(1, self.frame.shape[1]), \
            uv[1] * VIEW_H / max(1, self.frame.shape[0])

    def draw_overlay(self):
        c = self.canvas
        # 块
        for name, o in (self.scene.get("objects") or {}).items():
            uv = self._uv(o["X"], o["Y"])
            if not uv:
                continue
            u, v = uv
            c.create_oval(u - 9, v - 9, u + 9, v + 9, outline="#00ff66", width=2)
            c.create_text(u + 12, v - 12, anchor="w", fill="#00ff66",
                          font=("Consolas", 10),
                          text=f"{name} ({o['X']:.0f},{o['Y']:.0f}) "
                               f"{o.get('angle')}°")
        # 抓取点（黄）
        g = self.plan.get("grasp")
        if g:
            uv = self._uv(g["x"], g["y"])
            if uv:
                self._cross(uv, "#ffd400", "抓")
        # 预计落点（青）
        p = self.plan.get("place")
        if p:
            uv = self._uv(p["x"], p["y"])
            if uv:
                self._cross(uv, "#00e5ff", f"落点 z={p.get('z', 0):.0f}")
            tgt = self.plan.get("place_target")
            if tgt:
                tuv = self._uv(tgt[0], tgt[1])
                if tuv:
                    self._cross(tuv, "#0091ff", "目标")
                    c.create_line(tuv[0], tuv[1], uv[0], uv[1],
                                  fill="#00e5ff", dash=(4, 3))
        # TCP
        tcp = self.plan.get("tcp")
        if tcp:
            uv = self._uv(tcp[0], tcp[1])
            if uv:
                c.create_oval(uv[0] - 4, uv[1] - 4, uv[0] + 4, uv[1] + 4,
                              outline="#ffffff", width=2)
        # 角标
        c.create_text(10, 10, anchor="nw", fill="#0f0", font=("Consolas", 10),
                      text=("场景：" + (", ".join(
                          f"{k}({v['X']:.0f},{v['Y']:.0f})"
                          for k, v in (self.scene.get('objects') or {}).items()))
                          if self.scene else "（还没看）"))

    def _cross(self, uv, color, label):
        u, v = uv
        c = self.canvas
        c.create_line(u - 11, v, u + 11, v, fill=color, width=2)
        c.create_line(u, v - 11, u, v + 11, fill=color, width=2)
        c.create_text(u + 13, v + 13, anchor="w", fill=color,
                      font=("Consolas", 9), text=label)

    # ---------------- 动作 ---------------- #
    def _run(self, fn, done):
        """在后台跑一个耗时动作，完成后回主线程。"""
        def body():
            try:
                res = fn()
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            self.root.after(0, lambda: (done(res), setattr(self, "busy", False)))
        self.busy = True
        threading.Thread(target=body, daemon=True).start()

    def _ensure_arm(self):
        """整个界面只用这一条连接：抓完不断开，放着接着用。"""
        if self.arm is not None:
            return self.arm
        from .atoms import Atoms

        self.arm = Atoms().__enter__()
        print("[loop] 机械臂已连接（后续动作复用这条连接）")
        return self.arm

    def _drop_arm(self):
        """出错了才断开，下次动作重新连。"""
        if self.arm is None:
            return
        try:
            self.arm.__exit__(None, None, None)
        except Exception:
            pass
        self.arm = None
        print("[loop] 已断开机械臂（下次动作重连）")

    def _release_torque(self):
        """任务结束：松开舵机力矩（机械臂会自然下垂）。"""
        if self.arm is None:
            return
        try:
            self.arm.arm.release_torque()
            print("[loop] 任务成功，已松开力矩（机械臂会下垂，属正常）")
        except Exception as exc:
            print(f"[loop] 松力矩失败：{exc}")
        self._drop_arm()

    def _grab(self, warmup=3):
        """用界面这一路相机抓一帧（动作期间别的线程不会来抢）。"""
        last = None
        for _ in range(3):
            try:
                return self.cam.grab(warmup=warmup)
            except Exception as exc:
                last = exc
                time.sleep(0.25)
        raise RuntimeError(f"相机读帧失败：{last}")

    def do_look(self):
        if self.busy:
            return self.say("上一步还没完")
        self.say("归位 + 看…")

        def job():
            try:
                self._ensure_arm().home()  # 复用同一条连接，别开第二条
            except Exception as exc:
                print(f"[loop] 归位失败，直接拍：{exc}")
                self._drop_arm()
            time.sleep(0.4)
            frame = self._grab()
            return AL.step_look(self.cfg, verbose=False, home_first=False,
                                frame=frame)

        def done(res):
            if not res.get("ok"):
                return self.say(f"look 失败：{res.get('error')}")
            self.scene = res
            self.last_look = res
            self._fill(self.t_prompt, res.get("prompt") or "")
            self._fill(self.t_raw, res.get("raw") or "")
            self.summary = res.get("summary") or ""
            self._render_parsed()
            img = res.get("image")
            if img and Path(img).exists():
                REF_IMG.parent.mkdir(parents=True, exist_ok=True)
                Path(REF_IMG).write_bytes(Path(img).read_bytes())
                self._thumb(img)
            self.recompute_plan()
            self.say(f"看到 {len(res.get('objects') or {})} 个块")
        self._run(job, done)

    def _thumb(self, img_path):
        from PIL import Image, ImageTk
        try:
            im = Image.open(img_path)
            im.thumbnail((THUMB_W, THUMB_H))
            self.photo_sent = ImageTk.PhotoImage(im)
            self.thumb.config(image=self.photo_sent, text="")
            self.l_head.config(text=f"发给模型的画面：{img_path}")
        except Exception as exc:
            self.thumb.config(image="", text=f"缩略图失败：{exc}")

    def recompute_plan(self):
        """不动臂，只把抓取点 / 预计落点算出来显示。"""
        if not self.scene:
            return
        plan = {}
        try:
            g = AL.step_grasp(self.cfg, self.args.color, move=False,
                              home_first=False, verbose=False)
            if g.get("ok"):
                plan["grasp"] = {"x": g["x"], "y": g["y"], "z": AL.GRASP_Z}
            p = AL.step_place(self.cfg, self.args.to, move=False, verbose=False)
            if p.get("ok"):
                plan["place"] = {"x": p["x"], "y": p["y"], "z": p["place_z"]}
                plan["place_target"] = [p["x_center"], p["y_center"]]
            if self.plan.get("tcp"):
                plan["tcp"] = self.plan["tcp"]
        except Exception as exc:
            print(f"[loop] 计划失败：{exc}")
        self.plan = plan
        self._render_parsed()

    def _render_parsed(self):
        """解析栏 = look 的解析 + 计划（每次都整体重画，不累积）。"""
        plan = self.plan
        lines = []
        if "grasp" in plan:
            lines.append(f"抓取点    ({plan['grasp']['x']:.1f}, {plan['grasp']['y']:.1f}, "
                         f"z={plan['grasp']['z']:.0f})")
        if "place" in plan:
            lines.append(f"预计落点  ({plan['place']['x']:.1f}, {plan['place']['y']:.1f}, "
                         f"z={plan['place']['z']:.0f})")
            lines.append(f"目标块心  ({plan['place_target'][0]:.1f}, "
                         f"{plan['place_target'][1]:.1f})")
            d = ((plan["place"]["x"] - plan["place_target"][0]) ** 2 +
                 (plan["place"]["y"] - plan["place_target"][1]) ** 2) ** 0.5
            lines.append(f"落点离块心 {d:.1f}mm")
        text = (self.summary or "").strip()
        if lines:
            text += ("\n\n" if text else "") + "--- 计划 ---\n" + "\n".join(lines)
        self._fill(self.t_parsed, text or "（空）")

    def do_grasp(self):
        if self.busy:
            return self.say("上一步还没完")
        if not self.scene:
            return self.say("先按 L 看一眼")
        self.say(f"抓 {self.args.color}（move={self.args.move}）")

        def job():
            arm = self._ensure_arm()
            return AL.step_grasp(self.cfg, self.args.color,
                                 move=self.args.move, home_first=False,
                                 verbose=False, session=arm)

        def done(r):
            if not r.get("ok"):
                self._drop_arm()
            self.say(f"抓取{'成功' if r.get('ok') else '失败'}"
                     + ("" if r.get("ok") else f"：{r.get('error')}"))
        self._run(job, done)

    def do_place(self):
        if self.busy:
            return self.say("上一步还没完")
        if not self.scene:
            return self.say("先按 L 看一眼")
        self.say(f"放到 {self.args.to}（move={self.args.move}）")

        def job():
            arm = self._ensure_arm()      # 还连着就直接用，不重连
            return AL.step_place(self.cfg, self.args.to,
                                 move=self.args.move, verbose=False, session=arm)

        def done(r):
            if not r.get("ok"):
                self._drop_arm()
            self.say(f"放置{'成功' if r.get('ok') else '失败'}"
                     + ("" if r.get("ok") else f"：{r.get('error')}"))
            if r.get("ok") and r.get("tcp"):
                self.plan["tcp"] = r["tcp"]
        self._run(job, done)

    def do_check(self):
        if self.busy:
            return self.say("上一步还没完")
        if not REF_IMG.exists():
            return self.say("没有基准画面，先按 L")
        self.say("归位 + 判定…")

        def job():
            # 放完之后机械臂正压在目标上方，必须先归位否则拍不到结果
            try:
                self._ensure_arm().home()
            except Exception as exc:
                print(f"[loop] 归位失败，直接拍：{exc}")
                self._drop_arm()
            time.sleep(0.4)
            frame = self._grab()
            res = AL.look(self.cfg, frame)
            ctx = {}
            if self.scene.get("objects"):
                tgt = (self.scene["objects"].get(self.args.to) or {})
                ctx = {"src": self.args.color, "dst": self.args.to,
                       "dst_xy": (tgt.get("X"), tgt.get("Y")),
                       "dst_angle": tgt.get("angle")}
            imgs = [REF_IMG]
            if res.image:
                imgs.append(Path(res.image))
            out = V.judge(self.cfg, imgs, ctx, res.objects, verbose=False)
            out["_look"] = res
            return out

        def done(res):
            if res.get("_look"):
                self.scene = {"objects": res["_look"].objects, "ok": True}
                self._fill(self.t_raw, res.get("raw") or "")
            self._fill(self.t_prompt, res.get("prompt") or "")
            self._fill(self.t_parsed, V.format_judge(res))
            self.say(f"判定：{res.get('final')}")
            if res.get("success"):
                self._release_torque()
        self._run(job, done)

    # ---------------- 键 ---------------- #
    def on_key(self, event):
        k = event.keysym.lower()
        if k == "escape":
            self.quit()
        elif k == "l":
            self.do_look()
        elif k == "g":
            self.do_grasp()
        elif k == "p":
            self.do_place()
        elif k == "f":
            self.do_check()
        elif k == "r":
            self.recompute_plan()
            self.say("计划已重算")

    def quit(self):
        self._drop_arm()
        try:
            self.cam.close()
        except Exception:
            pass
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.loop_ui",
                                 description="agent_loop 的可视化版本")
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--color", default="red")
    ap.add_argument("--to", default="yellow")
    ap.add_argument("--move", action="store_true", help="真的动，否则只算")
    args = ap.parse_args(argv)
    if args.camera is None:
        try:
            cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
            args.camera = int((cfg.get("vision") or {}).get("camera_index", 0))
        except Exception:
            args.camera = 0
    LoopUI(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
