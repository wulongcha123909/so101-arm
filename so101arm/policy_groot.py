"""GR00T SO-101 策略推理运行器（policy_groot）。

用现成的 SO-101 checkpoint（如 `robocurve/gr00t-n1.7-so101-molmoact2`）做**纯推理**，
把「相机 + 关节 → 关节指令」这段决策整个交给模型，只保留安全钳制、限位、判定。

关键事实（对着 Isaac-GR00T 源码逐行核对过）：
  · 类路径是 `gr00t.policy.gr00t_policy.Gr00tPolicy`（不是 model.policy）
  · `get_action(obs)` 返回 **(action_dict, info)**，action 是 dict，键名来自 checkpoint
  · 观测三键固定为 `video` / `state` / `language`（不是 annotation）
  · 相机名、状态键名、时序长度（delta_indices）都写在 checkpoint 的 processor 里，
    必须动态读，不能写死 → 本模块加载后先 `_read_config()` 再拼观测
  · SO-101 的 embodiment_tag = `new_embodiment`（微调自定义机器人的标签）

用法：
    # ① 不加载模型，测"相机 + 臂 + 钳制"流水线（假动作）
    python -m so101arm.policy_groot --probe --dry
    python -m so101arm.policy_groot --probe

    # ② 下载后先打印 checkpoint 期望的键名/时序（不推理）
    python -m so101arm.policy_groot --model <本地目录> --dump-config

    # ③ 真模型 dry（看动作，不发臂）
    python -m so101arm.policy_groot --model <本地目录> --dry

    # ④ 真模型 + 真臂（先抬离桌面！）
    python -m so101arm.policy_groot --model <本地目录> --hz 10 --steps 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .hardware import LIMITS, clamp

# 我们这条臂的 6 关节顺序（与 lerobot JOINTS 一致）。喂给模型的 state / 读模型动作
# 都按这个顺序；**如果 checkpoint 的动作顺序不同，这里要对齐**（--dump-config 后可核对）。
JOINT_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]
GRIPPER_IDX = 5

# checkpoint 把 5 个臂关节和夹爪拆成两个键：single_arm（5 维）+ gripper（1 维）。
# 我们的 JOINT_ORDER = [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]，
# 所以 single_arm 对应前 5 个，gripper 对应最后一个。
def _state_slice(key: str) -> slice:
    """checkpoint 的 state/action 键 → JOINT_ORDER 里的切片。"""
    return slice(5, 6) if "gripper" in str(key).lower() else slice(0, 5)


DEFAULT_INSTRUCTION = "pick up the red block and put it on the yellow block"

_JOINT_MARGIN_DEG = 3.0


def build_observation(frames: dict[str, np.ndarray],
                      state_vec: np.ndarray,
                      instruction: str,
                      cfg: dict) -> dict:
    """按 checkpoint 的 modality 配置拼观测。

    cfg 由 Gr00tAdapter._read_config() 从 checkpoint 读出，形如：
      {"video": {"keys": [...], "T": int}, "state": {"keys": [...], "T": int},
       "language": {"key": str}}

    state_vec 是我们这条臂的 6 维关节向量（按 JOINT_ORDER）。本函数按 checkpoint
    的 state 键（如 single_arm / gripper）自动切片。

    观测契约（与 check_observation 一致）：
      video[key]    np.uint8    (B=1, T, H, W, 3)
      state[key]    np.float32  (B=1, T, D)
      language[key] [[str]]     (B=1, T=1)
    """
    T_video = cfg["video"]["T"]
    video = {}
    for k in cfg["video"]["keys"]:
        f = np.asarray(frames[k])
        if f.ndim == 3:
            f = f[None]                       # (1,H,W,3)
        if f.shape[0] == 1:
            f = np.repeat(f, T_video, axis=0)  # 时序不足就复制当前帧兜底
        video[k] = f.astype(np.uint8)[None]    # (1,T,H,W,3)

    T_state = cfg["state"]["T"]
    full = np.asarray(state_vec, np.float32)  # (6,) 按 JOINT_ORDER
    state = {}
    for k in cfg["state"]["keys"]:
        s = full[_state_slice(k)]             # (D,) 该键对应的切片
        s = np.repeat(s[None], T_state, axis=0)[None]  # (1,T,D)
        state[k] = s

    lang_key = cfg["language"]["key"]
    return {"video": video, "state": state, "language": {lang_key: [[instruction]]}}


def clamp_action(chunk: np.ndarray) -> np.ndarray:
    """把动作夹进限位（留 margin）。动作形状 (T, D)，D 按 JOINT_ORDER。"""
    out = chunk.astype(np.float32).copy()
    for i, name in enumerate(JOINT_ORDER):
        lo, hi = LIMITS[name]
        out[:, i] = np.clip(out[:, i], lo + _JOINT_MARGIN_DEG, hi - _JOINT_MARGIN_DEG)
    return out


def diagnose_action(chunk: np.ndarray, label: str = "") -> None:
    """打印动作块形状、每关节范围、越界情况。空转先看这个，别急着发臂。"""
    c = np.asarray(chunk)
    print(f"[policy] {label or 'chunk'} 形状 {c.shape}")
    if c.size == 0:
        print("  ⚠ 空动作")
        return
    if c.ndim == 1:
        c = c[None]
    bad = 0
    for i, name in enumerate(JOINT_ORDER):
        if i >= c.shape[1]:
            continue
        col = c[:, i]
        lo, hi = LIMITS[name]
        n_over = int(((col < lo) | (col > hi)).sum())
        bad += n_over
        print(f"    {name:<14} min {col.min():+8.1f}  max {col.max():+8.1f}"
              + (f"   ⚠ {n_over} 步越界 [{lo:.0f},{hi:.0f}]" if n_over else ""))
    if bad:
        print(f"  ⚠ 共 {bad} 个越界值，已由 clamp_action 拦下")
    if c.shape[1] != len(JOINT_ORDER):
        print(f"  ⚠ 动作维度 {c.shape[1]} ≠ 期望 {len(JOINT_ORDER)}（关节顺序可能对不上）")


def temporal_aggregate(buffer: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """ACT 式时序聚合：重叠动作块按权重平均。"""
    n = len(buffer)
    if n == 0:
        return np.zeros((0, len(JOINT_ORDER)), np.float32)
    length = max(a.shape[0] for a in buffer)
    acc = np.zeros((length, len(JOINT_ORDER)), np.float32)
    wsum = np.zeros(length, np.float32)
    for a, w in zip(buffer, weights):
        k = a.shape[0]
        acc[:k] += a * w
        wsum[:k] += w
    return acc / np.maximum(wsum, 1e-6)[:, None]


class Gr00tAdapter:
    """懒加载 GR00T 策略 + 可选 int8 主干量化 + 动态读 modality 配置。"""

    def __init__(self, model_path: str, *, embodiment_tag: str = "new_embodiment",
                 device: str = "cuda:0", quantize_int8: bool = False):
        self.model_path = model_path
        self.embodiment_tag = embodiment_tag
        self.device = device
        self.quantize_int8 = quantize_int8
        self.policy = None
        self.cfg: dict = {}

    def load(self):
        if self.policy is not None:
            return self.policy
        try:
            from gr00t.policy.gr00t_policy import Gr00tPolicy
        except Exception as exc:
            raise RuntimeError(
                "装不上 gr00t。确认当前解释器是 Python 3.10 的 gr00t 环境：\n"
                "  C:\\Users\\wlc\\miniconda3\\envs\\gr00t\\python.exe -c \"import gr00t\"\n"
                f"  原始错误：{exc}") from exc

        self.policy = Gr00tPolicy(embodiment_tag=self.embodiment_tag,
                                  model_path=self.model_path,
                                  device=self.device, strict=True)
        self._read_config()
        if self.quantize_int8:
            self._quantize_backbone_int8()
        return self.policy

    def _read_config(self):
        """从 checkpoint 的 processor 里读出真实键名和时序长度。"""
        mc = self.policy.modality_configs
        self.cfg = {
            "video": {"keys": list(mc["video"].modality_keys),
                      "T": len(mc["video"].delta_indices)},
            "state": {"keys": list(mc["state"].modality_keys),
                      "T": len(mc["state"].delta_indices)},
            "language": {"key": mc["language"].modality_keys[0]},
            "action": {"keys": list(mc["action"].modality_keys),
                       "T": len(mc["action"].delta_indices)},
        }

    def dump_config(self) -> str:
        self.load()
        lines = [f"embodiment_tag: {self.embodiment_tag}",
                 f"video keys  : {self.cfg['video']['keys']}  T={self.cfg['video']['T']}",
                 f"state keys  : {self.cfg['state']['keys']}  T={self.cfg['state']['T']}",
                 f"language key: {self.cfg['language']['key']}",
                 f"action keys : {self.cfg['action']['keys']}  T={self.cfg['action']['T']}"]
        return "\n".join(lines)

    def _quantize_backbone_int8(self) -> None:
        try:
            from torchao.quantization import quantize_, int8_weight_only
        except ImportError:
            print("[policy] torchao 未装，跳过 int8 量化（动作头保持 bf16）")
            return
        import torch

        model = self.policy.model
        for attr in ("backbone", "vlm", "vision_backbone", "qwen3_backbone", "vision"):
            m = getattr(model, attr, None)
            if m is not None:
                try:
                    quantize_(m, int8_weight_only())
                    print(f"[policy] 已对 model.{attr} 做 int8 量化（动作头未动）")
                    return
                except Exception as exc:
                    print(f"[policy] int8 量化 {attr} 失败：{exc}")
        print("[policy] 没找到可量化的 backbone 属性，保持 bf16（8GB 卡可能 OOM）")

    def act(self, frames: dict, state_vec: np.ndarray, instruction: str) -> np.ndarray:
        """返回动作块 (T, 6)。内部把 checkpoint 的多键动作（single_arm/gripper）合并回 6 维。"""
        self.load()
        obs = build_observation(frames, state_vec, instruction, self.cfg)
        action, _info = self.policy.get_action(obs)
        # action 是 dict，键如 ['single_arm', 'gripper']，各自形状 (1, T, Dk)。
        # 按切片放回 (T, 6)，顺序对齐 JOINT_ORDER。
        T = self.cfg["action"]["T"]
        merged = np.zeros((T, len(JOINT_ORDER)), np.float32)
        for k in self.cfg["action"]["keys"]:
            arr = np.asarray(action[k][0], np.float32)   # (T, Dk)
            if arr.ndim == 1:
                arr = arr[:, None]
            merged[:, _state_slice(k)] = arr
        return merged


class GrootRunner:
    """相机 + 臂 + 策略 的闭环。"""

    def __init__(self, adapter: Gr00tAdapter, *, front_cam: int, wrist_cam: int,
                 hz: float = 10.0, replan_every: int = 16, instruction: str = "",
                 use_arm: bool = True, probe: bool = False,
                 state_override: list[float] | None = None):
        self.adapter = adapter
        self.front_cam = front_cam
        self.wrist_cam = wrist_cam
        self.hz = float(hz)
        self.replan_every = int(replan_every)
        self.instruction = instruction or DEFAULT_INSTRUCTION
        self.use_arm = use_arm
        self.probe = probe
        self.state_override = state_override
        self.atoms = None

    def _grab_pair(self):
        """分时抓两路：本项目同一进程不能同时开两个 DSHOW 相机。"""
        from .camera import Camera

        with Camera(self.front_cam) as cam:
            front = cam.grab(warmup=3)
        if self.wrist_cam == self.front_cam:
            wrist = front
        else:
            with Camera(self.wrist_cam) as cam:
                wrist = cam.grab(warmup=3)
        return front, wrist

    def _read_joints(self) -> dict:
        return self.atoms.joints()

    def _fake_chunk(self) -> np.ndarray:
        j = self.atoms.joints() if self.atoms is not None else {k: 0.0 for k in JOINT_ORDER}
        base = np.array([[float(j[k]) for k in JOINT_ORDER]], np.float32)
        return np.repeat(base, self.replan_every, axis=0)

    def step(self) -> np.ndarray:
        front, wrist = self._grab_pair()
        if self.state_override is not None:
            joints = {n: self.state_override[i] for i, n in enumerate(JOINT_ORDER)}
        else:
            joints = self._read_joints() if self.atoms is not None else {k: 0.0 for k in JOINT_ORDER}
        if self.probe:
            return self._fake_chunk()
        self.adapter.load()   # 首次会加载模型 + 读 modality 配置（幂等）
        frames = {}
        for k in self.adapter.cfg["video"]["keys"]:
            frames[k] = front if "wrist" not in k else wrist
        state_vec = np.array([float(joints[j]) for j in JOINT_ORDER], np.float32)
        return clamp_action(self.adapter.act(frames, state_vec, self.instruction))

    def run_episode(self, max_steps: int = 200, aggregate_window: int = 3) -> list[np.ndarray]:
        from .atoms import Atoms

        executed: list[np.ndarray] = []
        self.atoms = Atoms()
        with self.atoms as a:
            print("[policy] 机械臂已连接。确认臂已抬离桌面，3 秒后开始…")
            time.sleep(3.0)
            agg: list[np.ndarray] = []
            for t in range(max_steps):
                chunk = self.step()
                if t % self.replan_every == 0:
                    agg.append(chunk)
                    if len(agg) > aggregate_window:
                        agg.pop(0)
                smooth = temporal_aggregate(agg, [1.0, 2.0, 3.0][-len(agg):]) if len(agg) > 1 else chunk
                for a in smooth[:self.replan_every if t % self.replan_every == 0 else 1]:
                    cmd = {name: float(a[i]) for i, name in enumerate(JOINT_ORDER)}
                    a.drv.send_raw(cmd)
                    executed.append(a[None])
                    time.sleep(1.0 / self.hz)
        return executed


def _decode_b64_img(b64: str) -> np.ndarray:
    """base64(JPEG) → BGR 图像。策略服务端用。"""
    import base64
    import cv2

    buf = base64.b64decode(b64)
    arr = np.frombuffer(buf, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def serve_loop(adapter: "Gr00tAdapter", port: int = 8765) -> None:
    """策略服务：跑在 gr00t 环境（Python 3.10），只出动作，不碰机械臂。

    协议（POST /act）：
      请求 JSON: {"front": "<base64 jpeg>", "wrist": "<base64 jpeg>",
                   "state": [6 个 float], "instruction": "..."}
      响应 JSON: {"ok": true, "action": [[16 行 x 6 列], ...]}
    """
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    adapter.load()
    print(f"[policy] 策略服务就绪：http://127.0.0.1:{port}/act")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n))
                front = _decode_b64_img(body["front"])
                wrist = _decode_b64_img(body["wrist"])
                state_vec = np.asarray(body["state"], np.float32)
                instruction = body.get("instruction", DEFAULT_INSTRUCTION)
                frames = {}
                for k in adapter.cfg["video"]["keys"]:
                    frames[k] = front if "wrist" not in str(k) else wrist
                action = adapter.act(frames, state_vec, instruction)
                self._reply(200, {"ok": True, "action": action.tolist()})
            except Exception as exc:
                self._reply(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def _reply(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):  # 静音每条请求日志
            pass

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.policy_groot",
                                 description="GR00T SO-101 策略推理")
    ap.add_argument("--model", default="robocurve/gr00t-n1.7-so101-molmoact2")
    ap.add_argument("--embodiment-tag", default="new_embodiment")
    ap.add_argument("--instruction", default="")
    ap.add_argument("--front-cam", type=int, default=None)
    ap.add_argument("--wrist-cam", type=int, default=None)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--replan-every", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--aggregate", type=int, default=3)
    ap.add_argument("--quantize-int8", action="store_true")
    ap.add_argument("--dump-config", action="store_true",
                    help="加载后打印 checkpoint 期望的键名/时序，然后退出")
    ap.add_argument("--serve", action="store_true",
                    help="策略服务模式（跑在 gr00t 环境，供 lerobot 环境的臂客户端调用）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--probe", action="store_true",
                    help="不加载模型，用假动作验证相机+臂+钳制流水线")
    ap.add_argument("--state", default="", help="--dry 时喂的 6 关节角（逗号分隔，按 JOINT_ORDER）")
    ap.add_argument("--dry", action="store_true", help="只跑一步打印动作，不发臂")
    args = ap.parse_args(argv)

    state_override = None
    if args.state:
        state_override = [float(x) for x in args.state.split(",")]
        assert len(state_override) == len(JOINT_ORDER), \
            f"--state 需要 {len(JOINT_ORDER)} 个数（{','.join(JOINT_ORDER)}）"

    try:
        import json
        cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
    except Exception:
        cfg = {}
    vis = cfg.get("vision", {})
    front_cam = args.front_cam if args.front_cam is not None else int(vis.get("camera_index", 0))
    wrist_cam = args.wrist_cam if args.wrist_cam is not None else int(vis.get("wrist_camera_index", 2))

    adapter = Gr00tAdapter(args.model, embodiment_tag=args.embodiment_tag,
                           quantize_int8=args.quantize_int8)

    if args.dump_config:
        print(adapter.dump_config())
        return 0

    if args.serve:
        serve_loop(adapter, port=args.port)
        return 0

    runner = GrootRunner(adapter, front_cam=front_cam, wrist_cam=wrist_cam,
                         hz=args.hz, replan_every=args.replan_every,
                         instruction=args.instruction, use_arm=not args.dry,
                         probe=args.probe, state_override=state_override)

    if args.dry:
        chunk = runner.step()
        print("[policy] 钳制后动作：")
        diagnose_action(chunk, "clamped")
        return 0

    runner.run_episode(max_steps=args.steps, aggregate_window=args.aggregate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
