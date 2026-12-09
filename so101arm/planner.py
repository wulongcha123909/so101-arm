"""规划器：项目的**主入口**，智能体调用链的编排者。

一条数据走完（四个环节，各归一个模块）：
  look    → skills.look（Cosmos-Reason2-2B 本地找块，出板坐标 + 角度）
  plan    → deepseek 文本 LLM（排 move_xyz/gripper/roll 序列，本文件 plan()）
  demo    → demo_tree（演示树，提供"上次怎么抓放"的参考）
  execute → atoms（逆解 + 插值 + 限位），结束归位 + 松力矩

用法：
    python -m so101arm.planner --test     # 只排序列不执行
    python -m so101arm.planner --run      # 开环执行（先抬离桌面！）
"""

from __future__ import annotations

import argparse
import json
import time

from . import skills
from .skills import _api_key, _post_json

PRIMITIVES = ("move_xyz", "gripper", "roll")

_PLAN_SYS = "You are a precise robot motion planner. Output ONLY valid JSON."

_PLAN_TMPL = """You control a 6-DOF tabletop robot arm. Board coordinates are millimeters.

Current object positions (board mm, angle = block orientation in degrees 0-90):
{scene}

{reference}
Task: {instruction}
Working heights: grasp z=10, transport z=80, place z=35.

You may ONLY output actions from this list:
  move_xyz(x, y, z)   -- move gripper to board coordinate (mm)
  gripper(open|close) -- open or close the gripper
  roll(yaw)           -- rotate gripper about its tool axis (degrees)

Rule: before descending to grasp a block, rotate the gripper to match the block's angle using roll(angle). If the angle is unknown, skip roll.

Example: pick a block at (10,20) angle 30 and place on a block at (30,40):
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

Output ONLY the JSON actions list. No markdown, no explanation."""


def _extract_json(text: str):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def demo_context(cfg: dict | None = None) -> str:
    """从最近一次演示树里取"怎么抓放"的参考文本。"""
    try:
        from .demo_tree import DemoTree, latest_demo

        d = latest_demo()
        if d is None:
            return ""
        dt = DemoTree.load(d)
        lines = [f"Demo reference (how this task was done before, demo={d.name}):",
                 f"  task: {dt.t['task']['label']}"]
        for c in dt.t.get("cycles", []):
            lines.append(f"  {c.get('summary', '')}")
        return "\n".join(lines)
    except Exception as exc:
        return f"(demo reference unavailable: {type(exc).__name__})"


def plan(cfg: dict, scene: dict, instruction: str, reference: str = "") -> dict:
    """scene：{color: {X, Y, angle}}（look 的板坐标）；返回 {ok, raw, actions}。"""
    judge = cfg.get("judge", {}) or {}
    key = _api_key(judge)
    if not key:
        return {"ok": False, "raw": "", "actions": [], "error": "没有 API key"}

    def _ang(o):
        a = o.get("angle")
        return "unknown" if a is None else f"{float(a):.0f}"

    scene_lines = "\n".join(f"  {n}: ({o.get('X')}, {o.get('Y')}), angle {_ang(o)}"
                            for n, o in scene.items())
    prompt = _PLAN_TMPL.format(scene=scene_lines or "  (unknown)",
                               reference=reference or "(no demo reference)",
                               instruction=instruction)
    payload = {
        "model": judge.get("model", "deepseek-chat"),
        "temperature": 0,
        "messages": [{"role": "system", "content": _PLAN_SYS},
                     {"role": "user", "content": prompt}],
    }
    base = judge.get("base_url", "https://api.deepseek.com/v1").rstrip("/")
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {key.strip()}"}
    try:
        data = _post_json(f"{base}/chat/completions", payload, headers,
                          timeout=int(judge.get("timeout_s", 90)))
        raw = data["choices"][0]["message"]["content"]
    except Exception as exc:
        return {"ok": False, "raw": "", "actions": [],
                "error": f"{type(exc).__name__}: {exc}"}

    obj = _extract_json(raw)
    if not isinstance(obj, dict):
        return {"ok": False, "raw": raw, "actions": [], "error": "没解析出 JSON"}
    actions = []
    for a in obj.get("actions", []):
        if not isinstance(a, dict):
            continue
        op = next((k for k in a if k in PRIMITIVES), None)
        if op:
            actions.append({op: a[op]})
    return {"ok": True, "raw": raw, "actions": actions, "error": ""}


def exec_plan(actions: list[dict]) -> list[dict]:
    """开环执行原语序列：不核验，一路跑完。结束归位 + 松力矩。"""
    from .atoms import Atoms

    out = []
    with Atoms() as a:
        for i, step in enumerate(actions, 1):
            op, arg = next(iter(step.items()))
            try:
                if op == "move_xyz":
                    a.move_xyz(*[float(x) for x in arg])
                elif op == "gripper":
                    a.gripper(open=(arg == "open"))
                elif op == "roll":
                    a.roll(float(arg))
                print(f"  {i}. {op}({arg})")
                out.append({"i": i, "op": op, "arg": arg})
            except Exception as exc:
                print(f"  {i}. {op} 出错：{type(exc).__name__}: {exc}")
                out.append({"i": i, "op": op, "error": f"{type(exc).__name__}: {exc}"})
                break

        # 任务结束：回到初始位置 + 松开力矩
        print("  任务结束：归位 + 松开力矩 …")
        try:
            a.home()
        except Exception as exc:
            print(f"  ⚠ 归位失败：{type(exc).__name__}: {exc}")
        try:
            a.arm.release_torque()
        except Exception as exc:
            print(f"  ⚠ 松力矩失败：{type(exc).__name__}: {exc}")
    return out


def run(cfg: dict, instruction: str) -> bool:
    """开环：look → plan → 直接执行（一次，不闭环）。"""
    print("[planner] look …")
    res = skills.look(cfg)
    if not res.ok:
        print(f"  ❌ look 失败：{res.error}")
        return False
    scene = {n: o for n, o in res.objects.items() if "X" in o and "Y" in o}
    if not scene:
        print("  ❌ look 没找到块")
        return False
    print("  场景：" + ", ".join(f"{n}({o['X']:.0f},{o['Y']:.0f})"
                               for n, o in scene.items()))
    r = plan(cfg, scene, instruction, demo_context(cfg))
    if not r.get("ok"):
        print(f"  ❌ 规划失败：{r.get('error')}")
        return False
    print(f"  序列 {len(r['actions'])} 步，开环执行 …")
    exec_plan(r["actions"])
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.planner")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--instruction", default="pick up the red block and place it on the yellow block")
    ap.add_argument("--test", action="store_true", help="只排序列不执行")
    ap.add_argument("--run", action="store_true",
                    help="开环执行（look→plan→直接执行，先抬离桌面！）")
    args = ap.parse_args(argv)

    cfg = json.loads(open(args.config, encoding="utf-8").read())

    if args.run:
        return 0 if run(cfg, args.instruction) else 1

    # 默认 / --test：只 look + plan + 打印，不执行
    print("[planner] 开局 look …")
    res = skills.look(cfg)
    if not res.ok:
        print(f"  ❌ look 失败：{res.error}")
        return 1
    scene = {n: o for n, o in res.objects.items() if "X" in o}
    print("  场景：" + ", ".join(f"{n}({o['X']:.0f},{o['Y']:.0f})"
                              for n, o in scene.items()))

    ref = demo_context(cfg)
    if ref:
        print("  演示参考已加载")

    print("[planner] 文本 LLM 排序列 …")
    t0 = time.time()
    r = plan(cfg, scene, args.instruction, ref)
    print(f"  用时 {time.time() - t0:.1f}s")
    if not r.get("ok"):
        print(f"  ❌ 规划失败：{r.get('error')}")
        print(f"  原始输出：{r.get('raw', '')[:500]}")
        return 1
    print("  序列：")
    for i, a in enumerate(r["actions"], 1):
        print(f"    {i}. {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
