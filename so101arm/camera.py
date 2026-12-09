"""相机抓帧：整个项目唯一的视频源。

从 calibrate_table.py 中抽出（2026-11 裁剪）。它和标定无关——
只是"打开 DSHOW 设备、抓一帧 BGR、坏帧重试、释放"。

USB 相机的两个硬约束（都踩过）：
  1. 反复开关后设备需要几秒才能重新占用 → 打开失败自动重试 4 次；
  2. 同一个进程里不能同时打开两个 DSHOW 相机 → 调用方必须分时使用
     （`record_session` 用"只开一次、复用"来规避，`servo` 用"先关再用"）。
"""

from __future__ import annotations

import threading
import time

class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        import cv2

        self.cv2 = cv2
        # USB 相机被反复开关后常常需要几秒才能重新占用，所以重试几次
        self.cap = None
        # 开关多次后设备要几秒才放得开：总共重试约 3 秒
        for attempt in range(8):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if cap.isOpened():
                self.cap = cap
                break
            cap.release()
            time.sleep(0.4)
        if self.cap is None:
            raise RuntimeError(
                f"打不开相机 index={index}。常见原因与处理：\n"
                f"  ① 还有人在用相机（`camrec` 录帧、别的 Python 进程、"
                f"OBS/相机预览窗口）→ 关掉它\n"
                f"  ② 上一次运行没退干净 → 等 3~5 秒再试，或拔插 USB\n"
                f"  ③ 相机序号变了 → 改 config.json 的 vision.camera_index\n"
                f"  ④ 正在用 `camrec` 录帧时，本进程应读 runs/cam/latest.jpg"
                f"（look 已自动这样做），若仍失败说明 latest.jpg 过期")

    def grab(self, warmup: int = 5):
        """读一帧。容许偶发失败（USB 相机在连续高速读取时会掉帧）。"""
        frame = None
        for attempt in range(warmup):
            ok, f = self.cap.read()
            if ok and f is not None:
                frame = f
            time.sleep(0.02)
        if frame is None:
            # 再试几次，别让一次掉帧把整个界面搞崩
            for _ in range(5):
                time.sleep(0.08)
                ok, f = self.cap.read()
                if ok and f is not None:
                    return f
            raise RuntimeError("相机读帧失败")
        return frame

    def close(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ThreadedCamera:
    """后台线程持续读帧（学 LeRobot OpenCVCamera）。

    相机只开一次；一个 daemon 线程死循环读硬件，把最新帧存进缓冲区。
    主循环调 read_latest() 非阻塞取最新帧——全程不开关相机，所以不卡。
    """

    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self._cam = Camera(index, width, height)   # 打开相机（含重试）
        self._latest = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._cam.grab(warmup=1)
                with self._lock:
                    self._latest = frame
            except Exception:
                time.sleep(0.01)

    def read_latest(self):
        """非阻塞取最新一帧（可能为 None，还没读到第一帧时）。"""
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._stop.set()
        try:
            self._cam.close()
        except Exception:
            pass

