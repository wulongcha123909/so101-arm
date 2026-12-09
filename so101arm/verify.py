"""放置结果判定：先问 VLM，再用计算机视觉兜底；两者不一致时**以 CV 为准**。

设计要点（都是为了"不硬编码"）
------------------------------
· 所有可调项都在 config.json 的 `verify` 段里：提示词模板、标签名、容差、投票次数
· 提示词模板用 `${占位符}`（string.Template），所以模板里写 JSON 大括号不用转义
· 标签名可在 config 里改，CV 也跟着用同一套名字
· VLM 只在"看得见"的层面判断；具体偏了多少毫米由 CV 给（模型对毫米不敏感）

输出统一是 dict：
    {"final": 标签, "offset_mm": 偏差, "angle_diff": 朝向差,
     "vlm": {...} | None, "cv": {...}, "agreement": bool | None,
     "prompt": 提示词, "raw": 模型原文, "image": 图片路径}
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from string import Template
import pathlib

import numpy as np

from .skills import _api_key, _data_url, _post_json

VERIFY_DIR = Path("runs/verify")
LOG_FILE = Path("runs/place_check.jsonl")

DEFAULT_PROMPT = """你在检查一次机械臂放置动作的结果。

图 1 是**放置之前**，图 2 是**放置之后**。${img_hint}

任务：把【${src}】方块放到【${dst}】方块上面。
参考信息：
  · 放置前 ${dst} 的大致位置：(${dst_x}, ${dst_y}) 毫米，朝向约 ${dst_angle}°
  · 相机的 X 轴向右、Y 轴向上，单位毫米
  · 判定容差：中心偏差 ${tol_mm} 毫米、朝向偏差 ${tol_deg} 度以内算放正

请先逐条回答下面 4 个问题（只答 yes / no / unclear）：
  1. 画面里能看到 ${src} 方块吗？
  2. 画面里能看到 ${dst} 方块吗？
  3. ${src} 方块是否在 ${dst} 方块的**正上方**（两者中心是否几乎重合）？
  4. ${src} 方块的边缘方向是否和 ${dst} 方块一致？

然后从下面这些标签里选**一个**作为结论：
${labels}

只输出 JSON，不要解释、不要代码块：
{
  "q1_src_visible": true,
  "q2_dst_visible": true,
  "q3_on_top": true,
  "q4_angle_matches": true,
  "evidence": "一句话写出你看到的依据",
  "verdict": "${success_label}",
  "confidence": 0.0,
  "offset_mm": 0
}
"""

DEFAULTS: dict = {
    "prompt": DEFAULT_PROMPT,
    "temperature": 0,
    "votes": 1,
    "tol_mm": 18.0,
    "tol_deg": 12.0,
    "max_offset_mm": 60.0,
    "img_hint": "对比这两张图，看动作有没有把块搬到位。",
    "labels": {
        "success": "success",
        "no_grasp": "fail_no_grasp",
        "dropped": "fail_dropped",
        "misplaced": "fail_misplaced",
        "unclear": "unclear",
    },
    "categories": {
        "success": "块稳稳压在目标上，位置和朝向都在容差内",
        "fail_no_grasp": "夹爪没夹到块（块没被搬动）",
        "fail_dropped": "搬运途中掉落，或块不在画面里/躺在别处",
        "fail_misplaced": "块放下了，但位置或朝向不对",
        "unclear": "看不清楚，无法判断",
    },
}


def settings(cfg: dict) -> dict:
    """合并 config 的 verify 段（缺的用默认值，也允许只覆盖一部分）。"""
    s = json.loads(json.dumps(DEFAULTS))         # 深拷贝
    user = (cfg or {}).get("verify") or {}
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(s.get(k), dict):
            s[k].update(v)
        else:
            s[k] = v
    return s


# --------------------------------------------------------------------------- #
# 提示词
# --------------------------------------------------------------------------- #
def build_prompt(s: dict, ctx: dict) -> str:
    """按 ${占位符} 渲染提示词；缺的字段给空串，模板里没写的也不报错。"""
    labels = "\n".join(f'  · "{name}"：{desc}'
                       for name, desc in s["categories"].items())
    dst_xy = ctx.get("dst_xy") or (None, None)
    dst_ang = ctx.get("dst_angle")
    fields = {
        "img_hint": s.get("img_hint", ""),
        "src": ctx.get("src", "?"),
        "dst": ctx.get("dst", "?"),
        "dst_x": f"{dst_xy[0]:.1f}" if dst_xy[0] is not None else "未知",
        "dst_y": f"{dst_xy[1]:.1f}" if dst_xy[1] is not None else "未知",
        "dst_angle": f"{dst_ang:.1f}" if dst_ang is not None else "未知",
        "tol_mm": f"{s['tol_mm']:.0f}",
        "tol_deg": f"{s['tol_deg']:.0f}",
        "labels": labels,
        "success_label": s["labels"]["success"],
    }
    return Template(s["prompt"]).safe_substitute(fields)


# --------------------------------------------------------------------------- #
# VLM
# --------------------------------------------------------------------------- #
def _as_list(images) -> list[Path]:
    if isinstance(images, (str, pathlib.PurePath)):
        images = [images]
    return [Path(x) for x in (images or [])]


def _one_call(cfg: dict, s: dict, prompt: str, images,
              timeout: int | None = None) -> tuple[str, dict | None, str]:
    judge_cfg = (cfg or {}).get("judge", {}) or {}
    key = _api_key(judge_cfg)
    if not key:
        return "", None, "没有 API key（环境变量和 config.judge.api_key 都是空的）"
    base = judge_cfg.get("base_url", "https://api.deepseek.com/v1").rstrip("/")
    paths = _as_list(images)
    if not paths:
        return "", None, "没有图片"
    content = [{"type": "text", "text": prompt}]
    for p in paths:
        content.append({"type": "image_url",
                        "image_url": {"url": _data_url(p)}})
    payload = {
        "model": judge_cfg.get("model", "deepseek-chat"),
        "temperature": s.get("temperature", 0),
        "messages": [{"role": "user", "content": content}],
    }
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {key.strip()}"}
    try:
        data = _post_json(f"{base}/chat/completions", payload, headers,
                          timeout=timeout or int(judge_cfg.get("timeout_s", 90)))
        raw = data["choices"][0]["message"]["content"]
    except Exception as exc:
        return "", None, f"调用失败：{type(exc).__name__}: {exc}"
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return raw, None, "模型没回 JSON"
    try:
        return raw, json.loads(raw[start:end + 1]), ""
    except json.JSONDecodeError as exc:
        return raw, None, f"JSON 解析失败：{exc}"


def ask_vlm(cfg: dict, s: dict, prompt: str, images,
            timeout: int | None = None) -> dict:
    """问 N 次取多数（N = verify.votes）；images 可以是单张或列表。"""
    paths = _as_list(images)
    if not paths:
        return {"ok": False, "error": "没有图片", "raw": "", "votes": 0}
    votes = max(1, int(s.get("votes", 1)))
    raws, parsed, errs = [], [], []
    for i in range(votes):
        raw, obj, err = _one_call(cfg, s, prompt, paths, timeout)
        raws.append(raw)
        if obj is not None:
            parsed.append(obj)
        if err:
            errs.append(err)
    if not parsed:
        return {"ok": False, "error": errs[-1] if errs else "没有有效回复",
                "raw": raws[-1] if raws else "", "votes": votes}

    names = [str(o.get("verdict", "")).strip() for o in parsed]
    tally: dict[str, int] = {}
    for n in names:
        tally[n] = tally.get(n, 0) + 1
    best = max(tally.items(), key=lambda kv: kv[1])

    known = set(s["categories"]) | set(s["labels"].values())
    verdict = best[0] if best[1] * 2 > votes else s["labels"]["unclear"]
    if known and verdict not in known:
        verdict = s["labels"]["unclear"]

    offs = [o.get("offset_mm") for o in parsed
            if isinstance(o.get("offset_mm"), (int, float))]
    confs = [o.get("confidence") for o in parsed
             if isinstance(o.get("confidence"), (int, float))]
    first = parsed[0]
    return {
        "ok": True, "verdict": verdict, "votes": votes,
        "vote_detail": tally, "error": errs[-1] if errs else "",
        "confidence": (sum(confs) / len(confs)) if confs else None,
        "offset_mm": (sum(offs) / len(offs)) if offs else None,
        "evidence": first.get("evidence", ""),
        "q": {k: v for k, v in first.items()
              if str(k).startswith("q") and isinstance(v, (bool, str))},
        "raw": raws[0] if raws else "",
    }


# --------------------------------------------------------------------------- #
# 计算机视觉兜底
# --------------------------------------------------------------------------- #
def cv_judge(s: dict, ctx: dict, objects: dict) -> dict:
    """纯几何判定：中心偏差 + 朝向偏差（数据来自 look 的板坐标）。"""
    L = s["labels"]
    out: dict = {"label": L["unclear"], "offset_mm": None, "angle_diff": None,
                 "src_xy": None, "dst_xy": ctx.get("dst_xy"),
                 "note": ""}

    if ctx.get("grasped") is False:
        out.update(label=L["no_grasp"], note="抓取阶段压紧量不足")
        return out

    src = (objects or {}).get(ctx.get("src"))
    if not src or "X" not in src:
        out.update(label=L["dropped"], note="画面里找不到被搬的那块")
        return out
    out["src_xy"] = (src["X"], src["Y"])

    dst_xy = ctx.get("dst_xy")
    if not dst_xy or dst_xy[0] is None:
        out.update(label=L["unclear"], note="不知道目标块原来的位置")
        return out

    dist = math.hypot(src["X"] - dst_xy[0], src["Y"] - dst_xy[1])
    out["offset_mm"] = round(dist, 1)

    dang = None
    if ctx.get("dst_angle") is not None and src.get("angle") is not None:
        d = abs(float(src["angle"]) - float(ctx["dst_angle"])) % 90.0
        dang = round(min(d, 90.0 - d), 1)
        out["angle_diff"] = dang

    within = dist <= float(s["tol_mm"])
    angled = (dang is None) or (dang <= float(s["tol_deg"]))
    if within and angled:
        out.update(label=L["success"], note="位置和朝向都在容差内")
    elif dist > float(s.get("max_offset_mm", 60.0)):
        out.update(label=L["misplaced"], note="离目标太远，基本没放上")
    else:
        why = []
        if not within:
            why.append(f"偏 {dist:.0f}mm")
        if not angled:
            why.append(f"歪 {dang:.0f}°")
        out.update(label=L["misplaced"], note="、".join(why))
    return out


# --------------------------------------------------------------------------- #
# 合并：VLM 先说，CV 兜底，不一致听 CV
# --------------------------------------------------------------------------- #
def judge(cfg: dict, images, ctx: dict, objects: dict | None = None,
          *, verbose: bool = True, timeout: int | None = None,
          use_cv: bool = True) -> dict:
    """images: [放置前, 放置后]（单张也接受，但会缺对比依据）。"""
    s = settings(cfg)
    paths = _as_list(images)
    prompt = build_prompt(s, ctx)
    res: dict = {"prompt": prompt,
                 "images": [str(p) for p in paths],
                 "image": str(paths[-1]) if paths else "",
                 "ctx": dict(ctx),
                 "settings": {k: v for k, v in s.items() if k != "prompt"}}

    vlm = ask_vlm(cfg, s, prompt, paths, timeout)
    res["vlm"] = vlm
    res["raw"] = vlm.get("raw", "")

    if use_cv:
        cv = cv_judge(s, ctx, objects or {})
    else:
        cv = {"label": None, "offset_mm": None, "angle_diff": None,
              "note": "未启用 CV（只问模型）"}
    res["cv"] = cv

    if not use_cv:
        res.update(final=(vlm.get("verdict") if vlm.get("ok")
                          else s["labels"]["unclear"]),
                   source="vlm", agreement=None,
                   offset_mm=(vlm.get("offset_mm") if vlm.get("ok") else None))
    elif not vlm.get("ok"):
        res.update(final=cv["label"], source="cv",
                   agreement=None, offset_mm=cv["offset_mm"])
    else:
        agree = vlm["verdict"] == cv["label"]
        res["agreement"] = agree
        # 不一致时以 CV 为准（用户指定）
        res["final"] = vlm["verdict"] if agree else cv["label"]
        res["source"] = "both" if agree else "cv(覆盖 VLM)"
        res["offset_mm"] = cv["offset_mm"]

    res["success"] = res["final"] == s["labels"]["success"]
    res["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if verbose:
        print(format_judge(res))
    return res


def format_judge(res: dict) -> str:
    s = res.get("settings") or {}
    L = (s.get("labels") or DEFAULTS["labels"])
    vlm, cv = res.get("vlm") or {}, res.get("cv") or {}
    off = res.get("offset_mm")
    lines = []
    v = "—" if not vlm.get("ok") else vlm.get("verdict")
    lines.append(f"  VLM {v}" +
                 (f"（{vlm.get('votes')} 票 {vlm.get('vote_detail')}）"
                  if vlm.get("ok") else f"（{vlm.get('error', '')}）"))
    if vlm.get("evidence"):
        lines.append(f"      依据：{vlm['evidence']}")
    lines.append(f"  CV  {cv.get('label')}（偏差 {cv.get('offset_mm')}mm"
                 + (f"，朝向差 {cv.get('angle_diff')}°"
                    if cv.get("angle_diff") is not None else "")
                 + f"；{cv.get('note', '')}）")
    if res.get("agreement") is False:
        lines.append("  ⚠ 两者不一致 → 按规则听 CV 的")
    final = res.get("final")
    mark = "✓" if res.get("success") else "✗"
    extra = f"，放歪了 {off:.0f}mm" if (res.get("success") and off) else ""
    lines.append(f"  结论 {mark} {final}{extra}")
    return "\n".join(lines)


def append_log(res: dict, path: Path = LOG_FILE) -> None:
    row = {
        "ts": res.get("ts"), "src": (res.get("ctx") or {}).get("src"),
        "dst": (res.get("ctx") or {}).get("dst"),
        "final": res.get("final"), "offset_mm": res.get("offset_mm"),
        "vlm": (res.get("vlm") or {}).get("verdict"),
        "cv": (res.get("cv") or {}).get("label"),
        "agree": res.get("agreement"), "image": res.get("image"),
    }
    if not row["ts"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
