"""技能层：look —— 用 VLM 找桌面上的彩色块（中心 + 旋转角），是智能体调用链的第一环。

职责分工（核心设计，记住这一句）：
  · 位置  → VLM 给（哪个块、在哪），VLM 擅长"语义"，不擅长"精确毫米"
  · 角度  → CV 给（HSV 掩膜 + 最小外接矩形），确定性、误差 <1°
  · 毫米  → 标定给（pixel_to_plane 单应变换 + board_frame 固定修正）

坐标链（从模型输出到板坐标）：
  VLM 像素/归一化坐标 → 实际像素 → 桌面毫米(单应) → +board_frame 修正 → (X, Y)

两种后端（读 config.vision.look_backend）：
  · "local" → _look_local()：本地 Cosmos-Reason2 服务（serve_vlm /look，端口 8766）
  · "api"   → _look_api()  ：云端 deepseek 等 OpenAI 兼容接口

用法：
    res = look(cfg)
    res.objects['red'] = {'u': 389.0, 'v': 192.0, 'angle': 30.0,
                          'X': 92.3, 'Y': 15.1}
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .board_frame import apply_board_fix
from .table_plane import pixel_to_plane


# 颜色阈值（只取亮面，阴影会掉出掩膜）
HSV_RANGES = {
    "red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
    # 阈值来自实测：黄块 H=19 S=121 V=255，桌面 H=11~12 → H 下限 16 就能分开
    "yellow": [((16, 95, 140), (40, 255, 255))],
    "green": [((40, 70, 60), (85, 255, 255))],
    "blue": [((95, 120, 60), (130, 255, 255))],
}

PLANE_FILE = Path("runs/calib/table_plane.json")
OUT_DIR = Path("runs/look")

PROMPT = """这是一张机械臂工作台的照片（垂直俯视）。

请找出画面里的彩色方块，输出每个方块的**中心像素坐标**和**旋转角**。
颜色从 红(red) / 黄(yellow) / 绿(green) / 蓝(blue) 里选，只报你确实看到的。

每个方块输出三个数：[u, v, angle]
  · u, v：方块**中心**的像素坐标，整数
  · angle：方块一条边与画面水平方向的夹角，取值 0~89，逆时针为正
  · 中心指**整个方块**的中心；方块下方可能有一条背光暗边，不要被它带偏

严格只输出 JSON，不要解释、不要代码块：
{{"red": [u, v, angle], "yellow": [u, v, angle]}}

找不到的颜色不要出现在 JSON 里。像素范围：x 0-{w}，y 0-{h}。"""


@dataclass
class LookResult:
    ok: bool = False
    prompt: str = ""
    image: str = ""                                # 发给模型的那张图
    raw: str = ""                                  # 模型原始回复
    objects: dict = field(default_factory=dict)    # {颜色: {u,v,angle,X,Y}}
    ms: int = 0
    error: str = ""


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def _data_url(path: str | Path) -> str:
    return ("data:image/jpeg;base64,"
            + base64.b64encode(Path(path).read_bytes()).decode())


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 60) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def _api_key(judge_cfg: dict) -> str:
    return (os.environ.get(judge_cfg.get("api_key_env", "DASHSCOPE_API_KEY"))
            or judge_cfg.get("api_key") or "")


def _pixel_to_board(cal: dict, u: float, v: float) -> tuple[float, float]:
    X, Y, _ = pixel_to_plane(u, v,
                             np.asarray(cal["intrinsics"]["k"]),
                             np.asarray(cal["intrinsics"]["dist"]),
                             np.asarray(cal["rvec"]),
                             np.asarray(cal["tvec"]))
    return apply_board_fix(float(X), float(Y))


def _parse_item(val) -> tuple[float, float, float | None] | None:
    """模型给的 [u, v] 或 [u, v, angle]，也兼容 {"center":[u,v],"angle":..}。"""
    if isinstance(val, dict):
        c = val.get("center") or val.get("uv") or val.get("point")
        a = val.get("angle")
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            return float(c[0]), float(c[1]), (float(a) if a is not None else None)
        return None
    if not isinstance(val, (list, tuple)) or len(val) < 2:
        return None
    try:
        u, v = float(val[0]), float(val[1])
        a = float(val[2]) if len(val) >= 3 else None
    except (TypeError, ValueError):
        return None
    return u, v, a


# --------------------------------------------------------------------------- #
# look
# --------------------------------------------------------------------------- #
def _board_points(contour, cal: dict, max_pts: int = 60) -> "np.ndarray":
    """轮廓点 → 板坐标 (mm)。透视在这里被消掉。"""
    from .table_plane import pixel_to_plane

    k = np.asarray(cal["intrinsics"]["k"])
    dist = np.asarray(cal["intrinsics"]["dist"])
    rvec = np.asarray(cal["rvec"])
    tvec = np.asarray(cal["tvec"])
    pts = contour.reshape(-1, 2)
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts).astype(int)
        pts = pts[idx]
    out = []
    for u, v in pts:
        try:
            X, Y, _ = pixel_to_plane(float(u), float(v), k, dist, rvec, tvec)
            out.append((X, Y))
        except Exception:
            continue
    return np.asarray(out, np.float32)


def cv_angle(frame, color: str, uv: tuple[float, float],
             radius: float = 50.0, cal: dict | None = None) -> float | None:
    """用颜色掩膜的最小外接矩形算方块角度（0~90，正方形的等价角）。

    返回 None 表示掩膜不合格，调用方应退回 VLM 的角度。
    """
    ranges = HSV_RANGES.get(str(color).lower())
    if ranges is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = None
    for lo, hi in ranges:
        part = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    if mask is None:
        return None
    h, w = mask.shape[:2]
    x0, y0 = int(max(0, uv[0] - radius)), int(max(0, uv[1] - radius))
    x1, y1 = int(min(w, uv[0] + radius)), int(min(h, uv[1] + radius))
    if x1 <= x0 or y1 <= y0:
        return None
    roi = np.zeros_like(mask)
    roi[y0:y1, x0:x1] = 255
    mask = cv2.bitwise_and(mask, roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if not (150.0 <= area <= 20000.0):
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw == 0 or bh == 0:
            continue
        if not (0.5 <= bw / float(bh) <= 2.0):
            continue
        fill = area / float(bw * bh)
        if fill < 0.55:                  # 太瘦长/残缺的不要
            continue
        if area * fill > best_area:      # 面积 × 填充率：偏好完整方正的那块
            best, best_area = c, area * fill
    if best is None:
        return None
    pts = None
    if cal is not None:
        try:
            bp = _board_points(best, cal)
            if len(bp) >= 5:
                pts = bp
        except Exception:
            pts = None
    fit = pts if pts is not None else best.reshape(-1, 2).astype(np.float32)
    ang = float(cv2.minAreaRect(fit)[2]) % 90.0
    return round(ang, 1)


# ---- look 后端 1：本地 Cosmos（serve_vlm /look，端口 8766）----
def _look_local(cfg: dict, frame: np.ndarray | None = None) -> LookResult:
    """用本地 Cosmos-Reason2 服务（serve_vlm /look）找块。角度仍用 CV。

    和 _look_api 的区别：位置交给本地 Cosmos，角度永远用 CV（Cosmos 不报角度）。
    """
    t0 = time.time()
    res = LookResult()
    vis = cfg.get("vision", {}) or {}

    if frame is None:
        from .camera import Camera

        with Camera(int(vis.get("camera_index", 0))) as cam:
            frame = cam.grab()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_path = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"
    cv2.imwrite(str(img_path), frame)
    res.image = str(img_path)

    url = (vis.get("local_vlm_url", "http://127.0.0.1:8766")).rstrip("/") + "/look"
    res.prompt = f"local Cosmos /look → {url}"
    payload = {"image": base64.b64encode(img_path.read_bytes()).decode()}
    try:
        data = _post_json(url, payload, {"Content-Type": "application/json"})
    except Exception as exc:
        res.error = f"本地 VLM 调用失败：{type(exc).__name__}: {exc}"
        res.ms = int((time.time() - t0) * 1000)
        return res

    if not isinstance(data, dict):
        res.error = "本地 VLM 返回不是 JSON"
        res.ms = int((time.time() - t0) * 1000)
        return res
    res.raw = data.get("raw", "") or str(data)[:500]
    if not data.get("ok"):
        res.error = f"本地 VLM 没找到块：{res.raw[:200]}"
        res.ms = int((time.time() - t0) * 1000)
        return res

    cal = (json.loads(PLANE_FILE.read_text(encoding="utf-8"))
           if PLANE_FILE.exists() else None)
    for name, o in (data.get("objects") or {}).items():
        if not isinstance(o, dict):
            continue
        u, v = float(o.get("u", 0.0)), float(o.get("v", 0.0))
        cv_ang = cv_angle(frame, name, (u, v), cal=cal)
        item = {"u": round(u, 1), "v": round(v, 1),
                "angle": cv_ang, "angle_cv": cv_ang, "angle_vlm": None}
        if cal is not None:
            try:
                X, Y = _pixel_to_board(cal, u, v)
                item.update({"X": round(X, 1), "Y": round(Y, 1)})
            except Exception as exc:
                item["board_error"] = str(exc)
        res.objects[str(name).lower()] = item

    res.ok = bool(res.objects)
    if not res.objects:
        res.error = res.error or "本地 VLM 没找到任何块"
    res.ms = int((time.time() - t0) * 1000)
    return res


# ---- look 总入口 + 后端 2：云端 VLM API（deepseek 等 OpenAI 接口）----
def look(cfg: dict, frame: np.ndarray | None = None, *,
         timeout: int | None = None, backend: str | None = None) -> LookResult:
    """找块总入口：按 backend 分派到本地 Cosmos 或云端 VLM API。

    两个后端遵循同一约定：VLM 只给位置，角度由 CV 算，像素再转板坐标。
    backend 不传则读 config.vision.look_backend（"local" / "api"）。
    """
    backend = backend or (cfg.get("vision", {}) or {}).get("look_backend", "api")
    if backend == "local":
        return _look_local(cfg, frame)
    return _look_api(cfg, frame, timeout=timeout)


def _look_api(cfg: dict, frame: np.ndarray | None = None, *,
              timeout: int | None = None) -> LookResult:
    """云端 VLM（deepseek 等 OpenAI 兼容接口）找块。与 _look_local 同一约定。"""
    t0 = time.time()
    res = LookResult()
    judge_cfg = cfg.get("judge", {}) or {}

    if frame is None:
        from .camera import Camera

        cam_index = int((cfg.get("vision", {}) or {}).get("camera_index", 0))
        with Camera(cam_index) as cam:
            frame = cam.grab()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_path = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"
    cv2.imwrite(str(img_path), frame)
    res.image = str(img_path)

    h, w = frame.shape[:2]
    res.prompt = PROMPT.format(w=w, h=h)

    key = _api_key(judge_cfg)
    if not key:
        res.error = "没有 API key（环境变量和 config.judge.api_key 都是空的）"
        res.ms = int((time.time() - t0) * 1000)
        return res

    base = judge_cfg.get("base_url", "https://api.deepseek.com/v1").rstrip("/")
    payload = {
        "model": judge_cfg.get("model", "deepseek-chat"),
        "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": res.prompt},
            {"type": "image_url", "image_url": {"url": _data_url(img_path)}},
        ]}],
    }
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {key.strip()}"}
    try:
        data = _post_json(f"{base}/chat/completions", payload, headers,
                          timeout=timeout or int(judge_cfg.get("timeout_s", 90)))
    except Exception as exc:
        res.error = f"调用失败：{type(exc).__name__}: {exc}"
        res.ms = int((time.time() - t0) * 1000)
        return res

    try:
        res.raw = data["choices"][0]["message"]["content"]
    except Exception:
        res.raw = json.dumps(data, ensure_ascii=False)[:2000]
        res.error = "返回结构不认识"
        res.ms = int((time.time() - t0) * 1000)
        return res

    start, end = res.raw.find("{"), res.raw.rfind("}")
    if start < 0 or end <= start:
        res.error = "模型没回 JSON"
        res.ms = int((time.time() - t0) * 1000)
        return res
    try:
        raw = json.loads(res.raw[start:end + 1])
    except json.JSONDecodeError as exc:
        res.error = f"JSON 解析失败：{exc}"
        res.ms = int((time.time() - t0) * 1000)
        return res

    cal = (json.loads(PLANE_FILE.read_text(encoding="utf-8"))
           if PLANE_FILE.exists() else None)
    for name, val in raw.items():
        item_uv = _parse_item(val)
        if item_uv is None:
            continue
        u, v, ang = item_uv
        vlm_ang = round(float(ang) % 90.0, 1) if ang is not None else None
        cv_ang = cv_angle(frame, name, (u, v), cal=cal)
        final_ang = cv_ang if cv_ang is not None else vlm_ang
        item = {"u": round(u, 1), "v": round(v, 1),
                "angle": final_ang, "angle_cv": cv_ang,
                "angle_vlm": vlm_ang}
        if cal is not None:
            try:
                X, Y = _pixel_to_board(cal, u, v)
                item.update({"X": round(X, 1), "Y": round(Y, 1)})
            except Exception as exc:
                item["board_error"] = str(exc)
        res.objects[str(name).lower()] = item

    res.ok = bool(res.objects)
    if not res.objects:
        res.error = res.error or "模型没找到任何块"
    res.ms = int((time.time() - t0) * 1000)
    return res


def format_result(res: LookResult) -> str:
    if not res.ok:
        return f"❌ {res.error}（{res.ms}ms）"
    lines = [f"✅ 找到 {len(res.objects)} 个块（{res.ms}ms）"]
    for name, o in res.objects.items():
        ang = o.get("angle")
        ang_txt = f"{ang:.1f}°" if ang is not None else "—"
        if o.get("angle_vlm") is not None:
            ang_txt += f"（CV {o.get('angle_cv')} / VLM {o['angle_vlm']}）"
        if "X" in o:
            lines.append(f"  {name}: px({o['u']:.0f},{o['v']:.0f}) 角度 {ang_txt} "
                         f"→ 板({o['X']:.1f},{o['Y']:.1f})")
        else:
            lines.append(f"  {name}: px({o['u']:.0f},{o['v']:.0f}) 角度 {ang_txt}  "
                         f"板坐标换算失败")
    return "\n".join(lines)
