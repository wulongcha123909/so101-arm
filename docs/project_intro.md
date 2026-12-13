# SO-101 智能机械臂项目 · 介绍文档

> 本文是项目介绍草稿。**标注 [已实现] / [部分实现] / [已设计·未实现] / [曾实现·已删]** 便于索引。

---

## 索引（目录）

- [3. 系统架构](#3-系统架构)
- [4. 关键设计决策](#4-关键设计决策)
- [5. 自进化](#5-自进化)
- [6. 规划中的技术](#6-规划中的技术)
  - [6.1 错误报告 Error Reporting [已设计·未实现]](#61-错误报告-error-reporting-已设计未实现)
  - [6.2 演示树 Demo Tree [已实现]](#62-演示树-demo-tree-已实现)
  - [6.4 TSR/FSR/SSR 指标 [已设计·未实现]](#64-tsrfsrssr-指标-已设计未实现)
- [8. 目录速览](#8-目录速览)
- [9. 参考资料](#9-参考资料)
  - [9.1 自进化](#91-自进化)
  - [9.2 错误报告 / 失败检测](#92-错误报告--失败检测)
  - [9.3 演示树 / 层次化视频分解](#93-演示树--层次化视频分解)
  - [9.4 资料 → 设计元素 → 状态 对照索引](#94-资料--设计元素--状态-对照索引)

## 3. 系统架构

```
┌────────────── 感知层 ──────────────┐
│ camera.py     相机抓帧              │
│ table_plane   像素 ↔ 板坐标         │
│ board_frame   相机→机械臂固定修正    │
│ kinematics    正逆解 + 标定模型      │
└───────────────────────────────────┘
         ↓
┌────────────── 技能层 ──────────────┐
│ skills.look   VLM 找块 + CV 算角    │
│ atoms         5 个原子动作           │
│ verify        VLM 判定 + CV 兜底     │
└───────────────────────────────────┘
         ↓
┌────────────── 应用层 ──────────────┐
│ agent_loop    look→抓→放→判定       │
│ loop_ui       可视化版（看预计落点）  │
│ teleop        手动遥操作界面         │
│ teleop_basic  主臂→从臂 最简遥操作   │
└───────────────────────────────────┘
         ↓
┌────────────── 数据/进化层 ──────────┐
│ record_demo   示范采集               │
│ demo_tree     演示树（RV-ICL 层次）  │
│ eval / train  lerobot 评估与微调     │  ← 仅 config 脚手架，未打通
└───────────────────────────────────┘
```

---

## 4. 关键设计决策

### 4.1 标定（毫米级精度从哪来）

- **桌面标定** `table_plane.json`：相机内参 + 板位姿，像素 → 板坐标（毫米）。
- **运动学标定** `base_transform.json`：11 个参数，正逆解一致。
- **Z 标定修正** `agent.z_fix`：用卷尺实测高度拟合的线性修正。
- **相机偏差修正** `board_frame`：像素换算出的板坐标与机械臂板坐标差 30mm，写死补偿。
- **角度在板坐标里算**：轮廓点先 `pixel_to_plane` 到桌面平面，再做最小外接矩形，消除透视偏差。

### 4.2 look：VLM 和 CV 分工

- **位置**：VLM 给中心点。
- **角度**：CV 给（HSV 掩膜 + 最小外接矩形，在板坐标拟合）；VLM 角度只作兜底。
- 教训：固定 HSV 阈值对亮面不鲁棒（黄块 S=121 卡在 120 阈值上，被切掉一块导致角度偏 37°）。
  改用实测校准后的阈值 + 「面积 × 填充率」选轮廓。

### 4.3 抓取 / 放置

- 步骤写死：张开 → 到块心上方 → 转腕 → 沿夹爪连线让开 `GRASP_NORMAL+GRASP_EXTRA_MM` → 下降 → 合爪 → 抬升。
- 偏移量、放置高度、搬运高度都是**集中参数**，可视化界面（loop_ui）直接显示"预计落点离目标多少 mm"。
- 已知问题（待修）：偏移方向在"计划"和"执行"间会因腕部 ±90° 等价角而差 90°，导致落点偏 18mm。

### 4.4 判定（任务成功/失败）

- **VLM 先判 + CV 兜底，不一致听 CV**。
- VLM 出 5 类标签，CV 用中心偏差 + 朝向差 + 容差阈值定标。
- 阈值在 `config.verify`（tol_mm=12、tol_deg=12）。
- 判定成功 → 松开力矩（任务结束卸力）。

---

## 5. 自进化

### 5.1 现状：数据闭环的雏形

1. **采集**：`record_demo` 记录人工遥操作（主臂 COM22 → 从臂 COM24）。
2. **结构化**：`demo_tree` 切成 `task → phase → moment → clip` 四层。
3. **评估/训练**：`config.eval`、`config.train` 字段存在（lerobot 评估 + ACT 微调），**循环尚未打通**。
4. **信号**：`verify` 判定结果落盘 `runs/place_check.jsonl`。
5. **递归自改进 RSI [已实现]**：`planner --run-rsi`（执行回执 + 集内恢复 + 跨集经验复用）。
6. **Harness 改写 [已实现]**：`planner --harness`（agent 生成/改写技能代码 + 达尔文选择）。

### 5.2 自进化循环（目标形态，[部分实现]）

```
遥操作示范 ──► 演示树 ──► 执行 ──► 判定(VLM+CV)
                        ▲          │
                        │       失败？
                        │        ├─ 是 ─► 错误报告 ─► 调参数/提示词 ─► 重试
                        │        └─ 否 ─► 记录成功轨迹 ─► 定期微调
                        └──────────────────────────────┘
```

- 虚线框：**未实现**（错误报告、参数自更新、评估-训练闭环）。

### 5.3 递归自改进 RSI [已实现]

两条路线（命令行开关选择，基础模型权重固定、不微调）：

| 命令 | 路线 | 机制 |
|---|---|---|
| `planner --run-rsi` | **LoopROS 风格**（约束即策略） | 执行回执 + 集内恢复 + 跨集经验复用 |
| `planner --harness` | **PhysicalRSI 风格**（Self-Harness） | agent 生成/改写技能代码 + 达尔文选择 |

- **执行回执**（`atoms._receipt`）：每个动作执行后读回真实关节角，判断"命令完成 ≠ 成功"。
- **集内恢复**（`planner.recover`）：三态判定（done / insufficient / deviation）+ 四动作恢复（relocalize / retract / re-approach / re-grasp）。
- **经验资源库**（`experience.py`）：版本化约束 + 运动参数 + 工具 + 观测 + 回执 + 结果，跨集复用前过"适用性（逻辑）+ 可行性（物理）"双重把关。
- **Harness 改写**（`harness.py`）：deepseek 生成 `def skill(a, ctx)` 技能代码，失败后改写，ast 白名单校验（禁止 import / 危险调用），达尔文式保留好版本。

---

## 6. 规划中的技术

### 6.1 错误报告 Error Reporting [已设计·未实现]

**借鉴**：AHA、SuccessVQA、REFLECT。

已设计的数据结构（在对话中定稿，尚未写成代码）：

```json
{
  "task": "pick red → place yellow",
  "stage": "place",                  // 哪一步失败（approach/grasp/transfer/place/retreat/check）
  "failure_type": "misplaced",       // 封闭集合：no_grasp / dropped / misplaced / misaligned / occlusion / unclear
  "offset_mm": 18.0,                 // CV 量化偏差
  "angle_diff_deg": 37.0,
  "evidence": ["frame_000421.jpg"],  // 证据帧
  "reason": "释放点比目标偏 18mm，且高度低于目标顶面",
  "suggestion": "PLACE_Z 从 35 提到 42，或检查偏移方向",
  "confidence": 0.9
}
```

**设计要点**（来自文献，尚未实现）：

1. **失败类型做成封闭集合**（AHA 的 7 类 → 本项目 6 类），便于统计和自动处理。
2. **数值归 CV、语义归 VLM**：`offset_mm`/`angle_diff` 由 `verify.cv_judge` 给，`reason`/`suggestion` 由 VLM 给。
3. **证据帧**：附失败瞬间前后几帧（对应演示树的 `clip` 概念）。
4. **落盘 + 可读**：写 `runs/errors/<ts>.json`，同时生成一段人话报告。

**用途**：喂回给系统（改 config 参数）或喂回给人（诊断）。

### 6.2 演示树 Demo Tree [已实现]

结构按 RV-ICL：

- `task` 整段关键帧 + 每周期摘要（"在 (53,58) 抓起，搬到 (66,125)，搬运 77mm"）
- `phase` 靠近并夹取 / 转移并放置 / 归位并检查（名字/简介在 config 可改）
- `moment` 夹爪闭合/张开（接触时刻）
- `clip` 接触前后 ±0.75s
- **只读工具**：list_phases / get_phase / list_moments / get_moment / get_clip

关键帧带**角色**（entry / pre_contact / contact / post_contact / exit / mid），优先取接触前后。


### 6.4 TSR/FSR/SSR 指标 [已设计·未实现]

借鉴 SeeDo 的三层指标，用于衡量"生成的计划 vs 示范"：

| 指标 | 含义 | 算法 |
|---|---|---|
| **TSR** | 计划与示范**完全一致**（内容+时序） | 严格逐项相等 |
| **FSR** | 只看**最终状态**对不对 | 最终关系对集合相等 |
| **SSR** | **部分完成度**：对了几步/总步数 | 双指针贪心匹配 |

**尚未实现**：`compare(pred_plan, gt_plan)` 与落盘。需要先从演示树抽"计划"（`pick(块) → place(块, relation)`）。

## 8. 目录速览

```
so101arm/
├── atoms.py        原子动作        ├── agent_loop.py   look→抓→放→判定
├── skills.py       look            ├── loop_ui.py      可视化 loop
├── verify.py       VLM+CV 判定     ├── teleop.py       手动遥操作
├── board_frame.py  相机修正        ├── teleop_basic.py 主从遥操作
├── kinematics.py   正逆解          ├── record_demo.py  示范采集
├── table_plane.py  像素↔板坐标     ├── demo_tree.py    演示树
├── camera.py       相机            ├── demo_recorder.py 采集器
├── hardware.py     连接/限位       └── selftest.py     自检
├── planner.py      规划器 + RSI
├── experience.py   经验资源库
└── harness.py      技能代码改写
```

---

## 9. 参考资料

### 9.1 自进化

- [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) — NeurIPS 2023，Princeton。自我反思范式源头。
- [Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291) — 2023，NVIDIA/Caltech。技能库 + 自动课程 + 迭代提示。
- [Eureka: Human-Level Reward Design via Coding Large Language Models](https://arxiv.org/abs/2310.12931) — ICLR 2024 Spotlight，NVIDIA。LLM 写奖励并用训练反馈迭代。
- [RoboCat: A Self-Improving Generalist Agent](https://arxiv.org/abs/2306.11706) — DeepMind 2023。机器人自我生成数据自我微调。
- [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020) — ICML 2024，Meta。自评自奖励闭环。
- [Open X-Embodiment / RT-X](https://arxiv.org/abs/2310.08864) — ICRA 2024。大规模跨机器人数据。
- [Agentic Robotics Survey + awesome list](https://github.com/jiaming-ai/awesome-agentic-robotics) — 面向持续自改进的综述。
- [LoopROS: A Deployable Embodied Recursive Self-Improvement Framework](https://arxiv.org/abs/2612.16642) — 2026，本项目 `--run-rsi` 的来源（约束即策略 + 执行回执 + 经验复用）。
- [PhysicalRSI 1.0: Recursive Self-Harness for Scaling Embodied Skills](https://mmlab.hk/research/PhysicalRSI) — 2026，港大 MMLab，本项目 `--harness` 的来源（Self-Harness + 改代码 + 达尔文选择）。

### 9.2 错误报告 / 失败检测

- [AHA: Detecting and Reasoning Over Failures in Robotic Manipulation](https://arxiv.org/abs/2410.00371) — ICLR 2025，NVIDIA，[代码](https://github.com/NVlabs/AHA)。
- [Vision-Language Models as Success Detectors (SuccessVQA)](https://arxiv.org/abs/2303.07280) — CoRL 2023。
- [REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction](https://arxiv.org/abs/2310.06221) — CoRL 2023。
- [Guardian: Detecting Robotic Planning and Execution Errors with VLMs](https://arxiv.org/abs/2512.01946) — 2025。

### 9.3 演示树 / 层次化视频分解

- [RV-ICL: Recursive Video In-Context Learning for Agentic Robot](https://arxiv.org/abs/2610.06843) — 2026，本项目演示树结构的来源。
- [SeeDo: VLM See, Robot Do](https://arxiv.org/abs/2410.08792) — 2024/2025，关键帧 + 视觉提示 + CoT。
- [Video ReCap: Recursive Captioning of Hour-Long Videos](https://arxiv.org/abs/2402.13250) — CVPR 2024，UNC/Meta。
- [KISA: Unified Keyframe Identifier and Skill Annotator](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kou24b/kou24b.pdf) — ICML 2024。
- Universal Visual Decomposer (UVD) — 2024，视觉嵌入相变自动切段。

### 9.4 资料 → 设计元素 → 状态 对照索引

| 资料 | 对应本项目设计元素 | 状态 |
|---|---|---|
| RV-ICL | 演示树 task/phase/moment/clip + 只读工具 | **已实现** |
| SeeDo | look 提示词、6 方位、CoT 四步、TSR/FSR/SSR | 提示词已实现；**指标未实现** |
| Video ReCap | 多层次时间表示 | 已体现在演示树层次 |
| KISA | 关键帧识别 + 技能标注 | 关键帧已实现；**技能语义标注未实现** |
| AHA | 错误报告（失败类型+推理+数据生成） | **已设计·未实现** |
| SuccessVQA | verify 的 VLM 判定 | 已实现 |
| REFLECT | 多模态层级摘要 + 解释 | **未实现** |
| Voyager | 技能库 / 参数自更新 | **未实现** |
| Reflexion | 失败 → 反思 → 改进 | **部分**（判定→松力矩，但无自动改参） |
| RoboCat | 自生成数据微调闭环 | **部分**（config 脚手架，未打通） |
| Eureka | 反馈信号回灌迭代 | **未实现** |
| Self-Rewarding LMs | 自判定奖励闭环 | 部分（verify 自判定，无训练回灌） |
| LoopROS | 执行回执 + 集内恢复 + 经验复用（`--run-rsi`） | **已实现** |
| PhysicalRSI | Self-Harness + 改代码 + 达尔文选择（`--harness`） | **已实现** |

> 状态标注：已实现 / 部分实现 / 已设计·未实现 / 曾实现·已删。
