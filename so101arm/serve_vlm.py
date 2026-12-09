"""Cosmos-Reason2-2B 本地服务（跑在 gr00t 环境 / Python 3.10，端口 8766）。

角色定位：**只做感知（look）**，不做规划。
  /look   一张图 → 块中心像素坐标（0-1000 归一化 → 自动换算成像素）
  /plan   保留的旧接口：2B 直接排序列，现已被 deepseek 取代（见下）

为什么 2B 只做 look、规划交给 deepseek（实测结论，不是理论偏好）：
  · 2B 能稳定找块（grounding），但排动作序列会乱序、JSON 坏、死循环
  · 所以 look 用本地 2B（免费、快、不联网），plan 用云端 deepseek（可靠）

关键设计（踩过坑）：
  · look 给图，plan **不给图**——图里的像素坐标会和板坐标 mm 混淆，2B 会乱
  · 模型只出"意图序列"，像素→板坐标、逆解、执行都在客户端

用法：
    python -m so101arm.serve_vlm --port 8766
    python -m so101arm.serve_vlm --test [--image runs/look/xxx.jpg]
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MODEL_ID = "nvidia/Cosmos-Reason2-2B"

LOOK_PROMPT = """Find the colored blocks in this image (a top-down view of a robot worktable).
For each color present among red, yellow, green, blue, give the center pixel coordinate as [u, v].
Answer in the following format:
<think>brief reasoning</think>
<answer>{"red": [u, v], "yellow": [u, v], ...}</answer>
Output ONLY valid JSON inside <answer>, no extra text."""

_PLAN_TMPL = """You control a 6-DOF tabletop robot arm. Board coordinates are in millimeters.
Object positions (board mm, angle = block orientation in degrees 0-90):
{objects}
Task: {instruction}
Working heights: grasp z=10, transport z=80, place z=35.

You may ONLY output actions from this list:
  move_xyz(x, y, z)   -- move gripper to board coordinate (mm)
  gripper(open|close) -- open or close the gripper
  roll(yaw)           -- rotate gripper about its tool axis (degrees)

Rule: before descending to grasp a block, rotate the gripper to match the block's angle using roll(angle). If the angle is unknown, skip roll.

Example: pick up a block at (10,20) angle 30 and place it on a block at (30,40):
{{"actions": [
  {{"move_xyz": [10, 20, 80]}},
  {{"gripper": "open"}},
  {{"roll": 30}},
  {{"move_xyz": [10, 20, 10]}},
  {{"gripper": "close"}},
  {{"move_xyz": [10, 20, 80]}},
  {{"move_xyz": [30, 40, 80]}},
  {{"move_xyz": [30, 40, 35]}},
  {{"gripper": "open"}}
]}}

Now output ONLY the JSON actions list for the task above. No markdown, no explanation."""

ALLOWED_OPS = {"move_xyz", "gripper", "roll"}


def _extract_json(text: str):
    """从模型输出里抠出 JSON（剥掉 <think>/<answer> 标签和多余文字）。"""
    if not text:
        return None
    m = re.search(r"<answer>(.*?)</answer>", text, re.S | re.I)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


# --------------------------------------------------------------------------- #
# VLM 封装：加载模型 → 推理 → 抠 JSON
# --------------------------------------------------------------------------- #
class CosmosVLM:
    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda"):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        print(f"[vlm] 加载 {model_id} …")
        # bf16 + sdpa：8GB 显存能跑；local_files_only：断网可用（权重已缓存本地）
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map=device,
            attn_implementation="sdpa", local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        self.model.eval()
        print("[vlm] 加载完成")

    def generate(self, prompt: str, image_rgb=None, max_new_tokens: int = 1024) -> str:
        import torch

        content = []
        if image_rgb is not None:
            content.append({"type": "image", "image": image_rgb})
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": [{"type": "text",
                                            "text": "You are a helpful robot assistant."}]},
            {"role": "user", "content": content},
        ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      do_sample=False, repetition_penalty=1.15)
        new = out[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True)

    def look(self, image_rgb) -> dict:
        raw = self.generate(LOOK_PROMPT, image_rgb=image_rgb, max_new_tokens=512)
        obj = _extract_json(raw)
        if not isinstance(obj, dict):
            return {"ok": False, "raw": raw, "objects": {}}
        W, H = image_rgb.size
        objects = {}
        for name, val in obj.items():
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                u, v = float(val[0]), float(val[1])
                # Qwen3-VL 系原生 grounding 用 0-1000 归一化坐标 → 转成实际像素
                u, v = u / 1000.0 * W, v / 1000.0 * H
                objects[str(name).lower()] = {"u": round(u, 1), "v": round(v, 1)}
        return {"ok": True, "raw": raw, "objects": objects}

    def plan(self, objects: dict, instruction: str) -> dict:
        """纯文本规划：不给图，只给板坐标 + 角度 + 指令 → 原语序列。"""
        def _ang(o):
            a = o.get("angle")
            return "unknown" if a is None else f"{float(a):.0f}"
        lines = "\n".join(f"  {n}: ({o.get('X')}, {o.get('Y')}) mm, angle {_ang(o)}"
                          for n, o in objects.items())
        prompt = _PLAN_TMPL.format(objects=lines or "  (unknown)",
                                   instruction=instruction)
        raw = self.generate(prompt, max_new_tokens=1024)
        obj = _extract_json(raw)
        if not isinstance(obj, dict):
            return {"ok": False, "raw": raw, "think": "", "actions": []}
        actions = obj.get("actions", [])
        # 过滤非法原语，只保留白名单里的，并去掉 label 之类多余键
        clean = []
        for a in actions:
            if not isinstance(a, dict):
                continue
            op = next((k for k in a if k in ALLOWED_OPS), None)
            if op:
                clean.append({op: a[op]})
        return {"ok": True, "raw": raw, "think": obj.get("think", ""),
                "actions": clean}


def _decode_bgr(b64: str) -> np.ndarray:
    import cv2

    buf = base64.b64decode(b64)
    arr = np.frombuffer(buf, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR


def _bgr_to_pil(bgr: np.ndarray):
    from PIL import Image

    return Image.fromarray(bgr[:, :, ::-1])  # BGR → RGB


# --------------------------------------------------------------------------- #
# HTTP 服务：/look /plan（多线程，供 lerobot 环境的主程序跨进程调用）
# --------------------------------------------------------------------------- #
def serve_loop(vlm: CosmosVLM, port: int = 8766) -> None:
    print(f"[vlm] 服务就绪：http://127.0.0.1:{port}/look  /plan")

    class H(BaseHTTPRequestHandler):
        def _reply(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n))
                if self.path.startswith("/look"):
                    img = _bgr_to_pil(_decode_bgr(body["image"]))
                    self._reply(200, vlm.look(img))
                elif self.path.startswith("/plan"):
                    self._reply(200, vlm.plan(body.get("objects", {}),
                                              body.get("instruction", "")))
                else:
                    self._reply(404, {"ok": False, "error": "unknown path"})
            except Exception as exc:
                self._reply(500, {"ok": False,
                                  "error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, *a):
            pass

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.serve_vlm",
                                 description="Cosmos-Reason2-2B 本地 VLM 服务")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--test", action="store_true", help="本地图测一次，不起服务")
    ap.add_argument("--image", default="")
    args = ap.parse_args(argv)

    vlm = CosmosVLM()

    if args.test:
        import glob
        import cv2
        from pathlib import Path

        img_path = args.image
        if not img_path:
            cands = sorted(glob.glob("runs/look/*.jpg"))
            img_path = cands[-1] if cands else ""
            print(f"[vlm] 用最近一张图：{img_path}")
        if not img_path or not Path(img_path).exists():
            print("没有可用图片，--image 指定一张")
            return 1
        frame = cv2.imread(img_path)
        print("--- look ---")
        look_res = vlm.look(_bgr_to_pil(frame))
        print(json.dumps(look_res, ensure_ascii=False, indent=2))
        print("\n--- plan（示例板坐标）---")
        plan_res = vlm.plan({"red": {"X": 52.7, "Y": 45.8},
                             "yellow": {"X": 93.1, "Y": 79.2}},
                            "pick up the red block and place it on the yellow block")
        print(json.dumps(plan_res, ensure_ascii=False, indent=2))
        return 0

    serve_loop(vlm, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
