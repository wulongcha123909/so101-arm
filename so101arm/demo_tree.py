"""把人工遥操作记录切成一棵"演示树"（结构按 RV-ICL）。

RV-ICL 的核心：示范不是一个 prompt，而是一个**层次**，智能体在里面"导航"。
层次由 sub-event（抓、放）切出来，从粗到细：

    L0 task    整段任务的关键帧          （先读这层做规划）
    L1 phase   靠近并夹取 / 转移并放置 / 归位并检查
    L2 moment  接触时刻（夹爪闭合 / 张开的那一帧）
    L3 clip    接触前后 ±N 帧（执行某一步时只装这一小段）

每层都通过**只读工具**暴露（list_/get_），智能体按需下钻。

切分依据（不靠模型，全是数据）：
  · 夹爪角度变化 → 抓取时刻(close)、释放时刻(open)
  · TCP 速度      → 波谷 = 关键帧（RV-ICL / SeeDo 都这么做）

用法：
    python -m so101arm.demo_tree runs/demos/20261127-153000
    python -m so101arm.demo_tree runs/demos/20261127-153000 --json
    python -m so101arm.demo_tree --latest
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEMO_ROOT = Path("runs/demos")

MANUAL_FILE = "manual.json"       # 人工标注（存在就用它覆盖自动结果）

# 夹爪角度阈值（度）：低于 closed 算夹住，高于 open 算张开
GRIPPER_CLOSED = 22.0
GRIPPER_OPEN = 38.0
CLIP_HALF = 6                 # 接触时刻前后各取几帧
KF_PER_PHASE = 4              # 每个阶段留几个关键帧
SPEED_QUANTILE = 0.25         # 波谷取速度最低的这一档


# --------------------------------------------------------------------------- #
# 读原始记录
# --------------------------------------------------------------------------- #
def load_demo(demo_dir: Path) -> dict:
    demo_dir = Path(demo_dir)
    samples = []
    for line in (demo_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            samples.append(json.loads(line))
    events = []
    ev_file = demo_dir / "events.jsonl"
    if ev_file.exists():
        for line in ev_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
    meta = json.loads((demo_dir / "meta.json").read_text(encoding="utf-8")) \
        if (demo_dir / "meta.json").exists() else {}
    return {"dir": str(demo_dir), "samples": samples, "events": events, "meta": meta}


def _gripper(sample: dict) -> float | None:
    g = sample.get("joints", {}).get("gripper")
    return None if g is None else float(g)


def _tcp(sample: dict) -> tuple[float, float, float]:
    t = sample.get("tcp") or (0.0, 0.0, 0.0)
    return float(t[0]), float(t[1]), float(t[2])


def tcp_speeds(samples: list[dict]) -> list[float]:
    """TCP 速度（mm/s），按采样间隔归一化。"""
    out = []
    for k, s in enumerate(samples):
        if k == 0:
            out.append(0.0)
            continue
        p0, p1 = _tcp(samples[k - 1]), _tcp(s)
        dt = max(1e-3, float(s.get("t", 0.0)) - float(samples[k - 1].get("t", 0.0)))
        out.append(math.dist(p0, p1) / dt)
    return out


def _smooth(v: list[float], k: int = 3) -> list[float]:
    if len(v) < k:
        return list(v)
    out = []
    for i in range(len(v)):
        lo, hi = max(0, i - k // 2), min(len(v), i + k // 2 + 1)
        out.append(sum(v[lo:hi]) / (hi - lo))
    return out


def valleys(speed: list[float], idx_range: range | None, k: int) -> list[int]:
    """在给定范围里找速度波谷（局部最小），最多取 k 个。"""
    idx_range = list(idx_range if idx_range is not None else range(len(speed)))
    if not idx_range:
        return []
    inner = [i for i in idx_range if 0 < i < len(speed) - 1]
    lo, hi = idx_range[0], idx_range[-1]
    mins = [i for i in idx_range[1:-1]
            if speed[i] <= speed[i - 1] and speed[i] <= speed[i + 1]]
    if not mins:                            # 没有局部最小就退化成最慢的几个点
        mins = sorted(idx_range, key=lambda i: speed[i])
    mins.sort(key=lambda i: speed[i])        # 慢的优先（波谷 = 动作分界）
    picked = []
    for cand in mins:
        if len(picked) >= k:
            break
        if all(abs(cand - p) > 2 for p in picked):
            picked.append(cand)
    for e in (lo, hi):                       # 段首段尾一定要有
        if all(abs(e - p) > 2 for p in picked):
            picked.append(e)
    return sorted(picked)


def load_manual(demo_dir: Path) -> dict:
    """读人工标注：{"moments":[{"i":..,"kind":"grasp|release"}], "keyframes":[i,..]}"""
    p = Path(demo_dir) / MANUAL_FILE
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_manual(demo_dir: Path, moments: list[dict], keyframes: list[int]) -> Path:
    p = Path(demo_dir) / MANUAL_FILE
    p.write_text(json.dumps({"moments": moments, "keyframes": sorted(set(keyframes))},
                            ensure_ascii=False, indent=1), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# 切段：夹爪闭合 = 抓取时刻，张开 = 释放时刻
# --------------------------------------------------------------------------- #
def contact_points(samples: list[dict]) -> list[dict]:
    """返回 [{kind: grasp|release, i, t, gripper}]。

    两个细节：
      · 状态用**第一帧**初始化：开头就是闭合的，不算"抓取"（否则会凭空多一个接触点）
      · 状态要连续 DWELL 帧稳定才承认，避免抖动
    """
    DWELL = 3
    first = next((_gripper(s) for s in samples if _gripper(s) is not None), None)
    if first is None:
        return []
    state = "closed" if first < GRIPPER_CLOSED else "open"

    out, streak, cand = [], 0, None
    for s in samples:
        g = _gripper(s)
        if g is None:
            continue
        want = ("closed" if g < GRIPPER_CLOSED else
                "open" if g > GRIPPER_OPEN else state)
        if want != state:
            streak = streak + 1 if want == cand else 1
            cand = want
            if streak >= DWELL:
                state = want
                streak, cand = 0, None
                out.append({"kind": "grasp" if state == "closed" else "release",
                            "i": s["i"], "t": s.get("t", 0.0), "gripper": g})
        else:
            streak, cand = 0, None
    return out


# 三段的名字和简介都可以在 config.json 的 demo.phases 里改
DEFAULT_PHASES = [
    {"name": "approach_grasp", "label": "靠近并夹取",
     "desc": "从起点接近目标物体，张开夹爪并闭合"},
    {"name": "transfer_place", "label": "转移并放置",
     "desc": "带着物体移动到目标位置，再张开夹爪释放"},
    {"name": "retreat_check", "label": "归位并检查",
     "desc": "释放后退开，回到安全高度或原位"},
]
CONFIG = Path("config.json")


def phase_spec(cfg: dict | None = None) -> list[dict]:
    """从 config.json 的 demo.phases 读三段定义；缺的用默认值补。"""
    if cfg is None:
        try:
            cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    user = ((cfg.get("demo") or {}).get("phases") or [])
    spec = []
    for n, d in enumerate(DEFAULT_PHASES):
        item = dict(d)
        if n < len(user) and isinstance(user[n], dict):
            item.update({k: v for k, v in user[n].items() if v is not None})
        spec.append(item)
    return spec


def held_intervals(contacts: list[dict],
                   require_release: bool = True) -> list[tuple[dict, dict | None]]:
    """把接触事件配对成"夹持区间"：抓取 → 释放。

    · 开头孤立的释放（录制开始时夹爪就是闭的）→ 忽略
    · 结尾只有抓取、没有释放（收工的时候顺手捏了一下）→ 默认也丢掉，
      因为它没有"放"这个动作，构不成一个抓放周期
    """
    held: list[tuple[dict, dict | None]] = []
    pending = None
    for c in contacts:
        if c["kind"] == "grasp":
            if pending is not None:            # 连续两个抓取，前一个没有释放
                held.append((pending, None))
            pending = c
        elif pending is not None:
            held.append((pending, c))
            pending = None
        # pending is None 的释放 = 开头那个孤立的，直接忽略
    if pending is not None and not require_release:
        held.append((pending, None))
    return held


def build_phases(samples: list[dict], contacts: list[dict],
                 spec: list[dict] | None = None) -> list[dict]:
    """每个"抓→放"周期切成三段；段名/简介来自 spec（config.demo.phases）。

    区间划分：靠近 [上一段归位中点, 抓取]，转移 [抓取, 释放]，归位 [释放, 下段中点]。
    """
    spec = spec or phase_spec()
    if not samples:
        return []
    first_i = samples[0]["i"]
    # 尾部常常是"拍完还站着不动"，按最后一次明显运动收尾，别把空转算进归位段
    moving = [s["i"] for k, s in enumerate(samples)
              if k > 0 and abs(s.get("t", 0) - samples[k - 1].get("t", 0)) >= 0
              and (abs(s["tcp"][0] - samples[k - 1]["tcp"][0])
                   + abs(s["tcp"][1] - samples[k - 1]["tcp"][1])
                   + abs(s["tcp"][2] - samples[k - 1]["tcp"][2])) > 1.0]
    last_i = samples[-1]["i"]
    if moving:
        tail = moving[-1]
        by_i_all = {s["i"]: k for k, s in enumerate(samples)}
        k_tail = by_i_all.get(tail, len(samples) - 1)
        k_end = min(len(samples) - 1, k_tail + int(1.2 * len(samples) / max(1e-6, samples[-1]["t"])))
        last_i = samples[k_end]["i"]
    held = held_intervals(contacts)

    phases = []
    prev_release = None
    for n, (g, r) in enumerate(held, 1):
        a_start = first_i if prev_release is None else (prev_release["i"] + g["i"]) // 2
        r_end = last_i
        if r is not None and n < len(held):
            r_end = (r["i"] + held[n][0]["i"]) // 2

        spans = [(0, a_start, g["i"]),
                 (1, g["i"], r["i"] if r else last_i)]
        if r is not None:
            spans.append((2, r["i"], r_end))
        for idx, i0, i1 in spans:
            if i1 <= i0:
                continue
            meta = spec[idx] if idx < len(spec) else DEFAULT_PHASES[idx]
            phases.append({
                "id": f"c{n}-{meta['name']}",
                "cycle": n,
                "name": meta["name"],
                "label": meta["label"],
                "desc": meta.get("desc", ""),
                "i0": i0, "i1": i1,
            })
        prev_release = r if r is not None else prev_release
    return phases


# --------------------------------------------------------------------------- #
# 组装树
# --------------------------------------------------------------------------- #
_FRAME_CACHE: dict[str, list[int]] = {}


def _frame_indices(demo_dir: Path) -> list[int]:
    key = str(demo_dir)
    if key not in _FRAME_CACHE:
        idx = []
        for p in (demo_dir / "frames").glob("*.jpg"):
            try:
                idx.append(int(p.stem))
            except ValueError:
                pass
        _FRAME_CACHE[key] = sorted(idx)
    return _FRAME_CACHE[key]


def _frame_path(demo_dir: Path, i: int) -> str | None:
    """第 i 号采样的画面；没有就退到最近的一张（录制时不一定每帧都存）。"""
    idx = _frame_indices(demo_dir)
    if not idx:
        return None
    best = min(idx, key=lambda k: abs(k - i))
    p = demo_dir / "frames" / f"{best:06d}.jpg"
    return str(p.relative_to(demo_dir).as_posix()) if p.exists() else None


def _kf(sample: dict, speed: list[float], demo_dir: Path,
        role: str | None = None) -> dict:
    """一个采样 → 关键帧条目（速度按采样序号取，不是按列表下标）。"""
    i = int(sample["i"])
    out = {"i": i, "t": sample.get("t", 0.0),
           "speed": round(speed[i - 1], 1) if 0 < i <= len(speed) else None,
           "frame": _frame_path(demo_dir, i)}
    if role:
        out["role"] = role
    return out


def contact_keyframes(samples: list[dict], by_i: dict, speed: list[float],
                      demo_dir: Path, phase: dict, contact_is: set[int] | None = None,
                      near: int = 4, cap: int = KF_PER_PHASE) -> list[dict]:
    """围绕接触时刻取关键帧。

    RV-ICL 的结论：接触前后那几帧最决定这一步成不成，所以优先取它们。
    角色：entry / pre_contact / contact / post_contact / mid
    """
    k0, k1 = by_i.get(phase["i0"], 0), by_i.get(phase["i1"], len(samples) - 1)
    end_k = by_i.get(phase["i1"])
    picks: list[tuple[str, int]] = [("entry", k0)]
    if end_k is not None:
        role = "contact" if (contact_is is None or phase["i1"] in contact_is) else "exit"
        picks += [("pre_contact", max(k0, end_k - near)),
                  (role, end_k),
                  ("post_contact", min(k1, end_k + near))]
    if k1 - k0 > 8:
        picks.append(("mid", (k0 + k1) // 2))

    out, seen = [], set()
    for role, k in picks:
        k = min(max(k, k0), k1)
        if k in seen:
            continue
        seen.add(k)
        out.append(_kf(samples[k], speed, demo_dir, role))
        if len(out) >= cap:
            break
    return out


def build_tree(demo_dir: Path, cfg: dict | None = None) -> dict:
    demo_dir = Path(demo_dir)
    raw = load_demo(demo_dir)
    samples, meta = raw["samples"], raw["meta"]
    if not samples:
        raise SystemExit(f"{demo_dir} 里没有采样")

    speed = _smooth(tcp_speeds(samples))
    by_i = {s["i"]: k for k, s in enumerate(samples)}
    manual = load_manual(demo_dir)
    contacts = contact_points(samples)
    if manual.get("moments"):
        contacts = []
        for m in manual["moments"]:
            i = int(m.get("i", 0))
            k = by_i.get(i)
            if k is None:
                continue
            contacts.append({"kind": m.get("kind", "grasp"), "i": i,
                             "t": samples[k].get("t", 0.0),
                             "gripper": _gripper(samples[k])})
        contacts.sort(key=lambda c: c["t"])
    phases = build_phases(samples, contacts, phase_spec(cfg))

    # L1：阶段 + 每阶段的关键帧
    manual_kf = [int(i) for i in (manual.get("keyframes") or []) if int(i) in by_i]
    for ph in phases:
        lo, hi = by_i.get(ph["i0"], 0), by_i.get(ph["i1"], len(samples) - 1)
        mine = [i for i in manual_kf if ph["i0"] <= i <= ph["i1"]]
        if mine:
            ph["keyframes"] = [_kf(samples[by_i[i]], speed, demo_dir, "manual")
                               for i in sorted(mine)]
            ph["keyframes_source"] = "manual"
        else:
            ph["keyframes"] = contact_keyframes(samples, by_i, speed, demo_dir, ph,
                                                {c["i"] for c in contacts})
            ph["keyframes_source"] = "auto"
        ph["duration_s"] = round(float(samples[hi].get("t", 0.0))
                                 - float(samples[lo].get("t", 0.0)), 2)
        ph["t0"], ph["t1"] = samples[lo].get("t", 0.0), samples[hi].get("t", 0.0)

    # L2：接触时刻（只保留真正参与"抓→放"的那些）
    used = []
    for g, r in held_intervals(contacts):
        used.append(g)
        if r is not None:
            used.append(r)
    used_ids = {c["i"] for c in used}
    moments = []
    for n, c in enumerate([c for c in contacts if c["i"] in used_ids], 1):
        ph = next((p for p in phases
                   if p["i0"] <= c["i"] <= p["i1"]), None)
        moments.append({
            "id": f"m{n}",
            "kind": c["kind"],
            "label": "夹爪闭合（抓取）" if c["kind"] == "grasp" else "夹爪张开（释放）",
            "i": c["i"], "t": c["t"], "gripper": c["gripper"],
            "phase": ph["id"] if ph else None,
            "frame": _frame_path(demo_dir, c["i"]),
            "tcp": _tcp(samples[by_i.get(c["i"], 0)]),
        })

    # L3：每个 moment 前后各 CLIP_HALF 帧
    clips = {}
    for m in moments:
        k = by_i.get(m["i"], 0)
        lo, hi = max(0, k - CLIP_HALF), min(len(samples), k + CLIP_HALF + 1)
        clips[m["id"]] = [_kf(samples[j], speed, demo_dir)
                          for j in range(lo, hi)]

    # L0：整段任务的关键帧
    if manual_kf:
        task_kf = [_kf(samples[by_i[i]], speed, demo_dir) for i in sorted(manual_kf)]
    else:
        task_kf = [_kf(samples[k], speed, demo_dir)
                   for k in valleys(speed, range(len(samples)), 8)]

    return {
        "version": 1,
        "source": "rv-icl",
        "manual": bool(manual),
        "dir": str(demo_dir),
        "meta": meta,
        "stats": {"samples": len(samples), "frames": len(list((demo_dir / 'frames').glob('*.jpg'))),
                  "duration_s": round(float(samples[-1].get("t", 0.0)), 2),
                  "cycles": max((p["cycle"] for p in phases), default=0),
                  "phases": len(phases), "moments": len(moments)},
        "task": {"id": "task", "label": meta.get("label") or "人工示范",
                 "keyframes": task_kf},
        "cycles": _cycle_summaries(samples, by_i, contacts),
        "phases": phases,
        "moments": moments,
        "clips": clips,
        "tools": [
            {"name": "list_phases", "args": [], "desc": "列出三段阶段（粗层，先读这个）"},
            {"name": "get_phase", "args": ["phase_id"], "desc": "某阶段的关键帧与时长"},
            {"name": "list_moments", "args": [], "desc": "列出抓取/释放时刻"},
            {"name": "get_moment", "args": ["moment_id"], "desc": "某接触时刻的单帧"},
            {"name": "get_clip", "args": ["moment_id"], "desc": "该时刻前后 ±6 帧"},
        ],
    }


def _cycle_summaries(samples: list[dict], by_i: dict,
                     contacts: list[dict]) -> list[dict]:
    """每个抓放周期一句话：在哪抓、在哪放、搬了多远。"""
    out = []
    for n, (g, r) in enumerate(held_intervals(contacts), 1):
        if r is None:
            continue
        p0 = samples[by_i[g["i"]]].get("tcp") or (0, 0, 0)
        p1 = samples[by_i[r["i"]]].get("tcp") or (0, 0, 0)
        dist = math.dist(p0, p1)
        out.append({
            "id": f"c{n}",
            "grasp_t": g["t"], "release_t": r["t"],
            "grasp_xy": [round(p0[0], 1), round(p0[1], 1)],
            "release_xy": [round(p1[0], 1), round(p1[1], 1)],
            "carry_mm": round(dist, 1),
            "summary": (f"在 ({p0[0]:.0f},{p0[1]:.0f}) 抓起，"
                        f"搬到 ({p1[0]:.0f},{p1[1]:.0f}) 放下，"
                        f"搬运 {dist:.0f}mm，用时 {r['t'] - g['t']:.1f}s"),
        })
    return out


# --------------------------------------------------------------------------- #
# 只读工具（给智能体"走进树里"）
# --------------------------------------------------------------------------- #
class DemoTree:
    """RV-ICL 里的\"只读工具\"：只能看，不能改。"""

    def __init__(self, tree: dict):
        self.t = tree

    @classmethod
    def load(cls, demo_dir: Path) -> "DemoTree":
        path = Path(demo_dir) / "tree.json"
        if path.exists():
            return cls(json.loads(path.read_text(encoding="utf-8")))
        return cls(build_tree(demo_dir))

    # --- L0 ---
    def task(self) -> dict:
        return self.t["task"]

    # --- L1 ---
    def list_phases(self) -> list[dict]:
        return [{"id": p["id"], "label": p["label"], "t0": p["t0"], "t1": p["t1"],
                 "duration_s": p["duration_s"]} for p in self.t["phases"]]

    def get_phase(self, phase_id: str) -> dict | None:
        return next((p for p in self.t["phases"] if p["id"] == phase_id), None)

    # --- L2 ---
    def list_moments(self) -> list[dict]:
        return [{"id": m["id"], "kind": m["kind"], "t": m["t"],
                 "phase": m["phase"]} for m in self.t["moments"]]

    def get_moment(self, moment_id: str) -> dict | None:
        return next((m for m in self.t["moments"] if m["id"] == moment_id), None)

    # --- L3 ---
    def get_clip(self, moment_id: str) -> list[dict]:
        return self.t["clips"].get(moment_id, [])

    def outline(self) -> str:
        st = self.t["stats"]
        lines = [f"任务：{self.t['task']['label']}  "
                 f"（{st['samples']} 采样 / {st['duration_s']}s / {st['cycles']} 个周期）",
                 f"  关键帧 {len(self.t['task']['keyframes'])} 张"]
        for p in self.t["phases"]:
            lines.append(f"  [{p['id']}] {p['label']:<8} {p['t0']:6.2f}–{p['t1']:6.2f}s  "
                         f"{p['duration_s']:5.2f}s  关键帧 {len(p['keyframes'])}")
            if p.get("desc"):
                lines.append(f"         └ {p['desc']}")
        for c in self.t.get("cycles", []):
            lines.append(f"  ({c['id']}) {c['summary']}")
        for m in self.t["moments"]:
            lines.append(f"     ({m['id']}) {m['label']} @ {m['t']:.2f}s  "
                         f"夹爪={m['gripper']:.1f}°  片段 {len(self.get_clip(m['id']))} 帧")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
def latest_demo() -> Path | None:
    """最近一次真实录制（跳过 _ 开头的测试目录），按修改时间排。"""
    ds = [p for p in DEMO_ROOT.glob("*")
          if (p / "samples.jsonl").exists() and not p.name.startswith("_")]
    if not ds:
        return None
    return max(ds, key=lambda p: (p / "samples.jsonl").stat().st_mtime)


def rebuild(demo_dir: Path, cfg: dict | None = None) -> dict:
    """重新建树并写回 tree.json（标注工具保存后调它）。"""
    tree = build_tree(Path(demo_dir), cfg)
    (Path(demo_dir) / "tree.json").write_text(
        json.dumps(tree, ensure_ascii=False, indent=1), encoding="utf-8")
    return tree


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="so101arm.demo_tree")
    ap.add_argument("demo", nargs="?", default=None, help="runs/demos/<时间戳>")
    ap.add_argument("--latest", action="store_true", help="用最近一次录制")
    ap.add_argument("--json", action="store_true", help="打印完整 tree.json")
    args = ap.parse_args(argv)

    d = Path(args.demo) if args.demo else (latest_demo() if args.latest else None)
    if not d or not (d / "samples.jsonl").exists():
        print("找不到录制：给一个 runs/demos/<时间戳>，或用 --latest")
        return 2

    tree = build_tree(d)
    (d / "tree.json").write_text(json.dumps(tree, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    if args.json:
        print(json.dumps(tree, ensure_ascii=False, indent=1))
    else:
        print(DemoTree(tree).outline())
        print(f"\n  → 已写 {d / 'tree.json'}")
        print("  只读工具：" + ", ".join(t["name"] for t in tree["tools"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
