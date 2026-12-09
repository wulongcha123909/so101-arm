"""记录人工遥操作数据（供 demo_tree 切成三段用）。

记录内容（写进 runs/demos/<时间戳>/）：
  meta.json       环境、标定、开始时间
  samples.jsonl   每帧一行的关节 / TCP / 工具轴 / 夹爪
  events.jsonl    事件（夹爪开合、按键、手动打点）
  frames/*.jpg    按采样序号命名的画面

用法（在 teleop 里按 R 开始/结束）：
    from .demo_recorder import Recorder
    rec = Recorder(cfg)
    rec.start()
    rec.sample(joints, tcp, tool_deg)
    rec.frame(bgr, idx)
    rec.event("gripper_close")
    rec.stop()
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

DEMO_ROOT = Path("runs/demos")


class Recorder:
    def __init__(self, cfg: dict | None = None, label: str = ""):
        self.cfg = cfg or {}
        self.label = label
        self.dir: Path | None = None
        self._samples = None
        self._events = None
        self._t0 = 0.0
        self.n = 0
        self.n_frames = 0
        self.n_frames_wrist = 0
        self.events = 0

    # ---------------- 生命周期 ---------------- #
    @property
    def active(self) -> bool:
        return self.dir is not None and self._samples is not None

    def start(self, label: str | None = None) -> Path:
        if label is not None:
            self.label = label
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = DEMO_ROOT / stamp
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.dir / "frames_wrist").mkdir(parents=True, exist_ok=True)
        self._samples = (self.dir / "samples.jsonl").open("a", encoding="utf-8")
        self._events = (self.dir / "events.jsonl").open("a", encoding="utf-8")
        self._t0 = time.time()
        self.n = self.n_frames = self.n_frames_wrist = self.events = 0
        meta = {
            "ts": stamp,
            "label": self.label,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "camera": (self.cfg.get("vision") or {}).get("camera_index"),
            "calib": self._calib_digest(),
            "note": "人工遥操作示范；按 R 开始/结束",
        }
        (self.dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return self.dir

    @staticmethod
    def _calib_digest() -> dict:
        out = {}
        for name in ("base_transform.json", "table_plane.json"):
            p = Path("runs/calib") / name
            try:
                out[name] = bool(p.exists()) and p.stat().st_size
            except OSError:
                out[name] = None
        return out

    def stop(self) -> dict:
        summary = {"dir": str(self.dir) if self.dir else None,
                   "samples": self.n, "frames": self.n_frames,
                   "frames_wrist": self.n_frames_wrist,
                   "events": self.events}
        for fh in (self._samples, self._events):
            try:
                fh and fh.close()
            except Exception:
                pass
        if self.dir:
            (self.dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        self._samples = self._events = None
        return summary

    # ---------------- 写入 ---------------- #
    def sample(self, joints: dict, tcp, tool_deg: float | None = None) -> int:
        """写一行采样，返回序号（帧文件名用它）。"""
        if not self.active:
            return 0
        self.n += 1
        rec = {
            "i": self.n,
            "t": round(time.time() - self._t0, 3),
            "joints": {k: round(float(v), 3) for k, v in (joints or {}).items()},
            "tcp": [round(float(v), 2) for v in (tcp or (0.0, 0.0, 0.0))],
            "tool": None if tool_deg is None else round(float(tool_deg), 2),
        }
        self._samples.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self.n

    def frame(self, image, idx: int | None = None) -> Path | None:
        """存一帧画面；idx 用采样序号，保证能对上。"""
        if not self.active or image is None:
            return None
        idx = idx or self.n
        p = self.dir / "frames" / f"{idx:06d}.jpg"
        try:
            cv2.imwrite(str(p), image)
            self.n_frames += 1
            return p
        except Exception:
            return None

    def frame_wrist(self, image, idx: int | None = None) -> Path | None:
        """存一帧腕部相机画面到 frames_wrist/。"""
        if not self.active or image is None:
            return None
        idx = idx or self.n
        p = self.dir / "frames_wrist" / f"{idx:06d}.jpg"
        try:
            cv2.imwrite(str(p), image)
            self.n_frames_wrist += 1
            return p
        except Exception:
            return None

    def event(self, kind: str, **kw) -> None:
        if not self.active:
            return
        self.events += 1
        rec = {"i": self.n, "t": round(time.time() - self._t0, 3), "kind": kind}
        rec.update({k: (round(float(v), 2) if isinstance(v, (int, float)) else v)
                    for k, v in kw.items()})
        self._events.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._events.flush()

    def status(self) -> str:
        if not self.active:
            return "未录制"
        return f"录制中 {self.n} 采样 / {self.n_frames} 帧"
