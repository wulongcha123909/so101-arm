# so101-arm

低成本桌面机械臂 **SO-101（SO-ARM101）** 的**具身自进化系统**。核心是**"看 → 想 → 动 → 判"四模型分工 + 两条递归自改进（RSI）闭环**，让机器人从失败中自我改进、跨任务积累经验——**基础模型权重固定，不微调**。

- **感知**：本地 Cosmos-Reason2-2B 找块（看）
- **规划**：云端 deepseek-chat 排序列（想）
- **执行**：经典逆运动学开环（动）
- **判定**：VLM + CV 判结果（判）
- **自进化**：`--run-rsi`（LoopROS 约束复用）+ `--harness`（PhysicalRSI 代码改写）

> 默认任务：把红色方块放到黄色方块上。
>
> **新队友？** 先读 [docs/getting-started.md](docs/getting-started.md)。
> **想了解自进化设计？** 读 [docs/loopros-rsi-design.md](docs/loopros-rsi-design.md)。

---

## 一句话架构

```
相机拍照
   │
   ▼
① look   本地 Cosmos-Reason2-2B 找块，输出板坐标 + 角度
   │
   ▼
② plan   云端 deepseek-chat 排动作序列（move_xyz / gripper / roll）
   │
   ▼
③ exec   atoms 逆运动学开环执行，结束归位 + 松力矩
   │
   ▼
④ verify VLM + CV 判定放置结果（不一致听 CV）
```

**核心设计**：VLM 只出"意图"（哪个块、在哪），**数值不信任模型**——角度用 CV 算，像素→毫米用单应标定，关节角用逆解。

---

## 自进化（递归自改进 RSI）—— 核心亮点

机器人从失败中自我改进，基础模型权重**固定不微调**，改进靠"约束/经验/代码"的迭代。两条路线：

| 命令 | 借鉴 | 机制 |
|---|---|---|
| `planner --run-rsi` | **[LoopROS](https://arxiv.org/abs/2612.16642)**（约束即策略） | 执行回执 + 集内恢复 + 跨集经验复用 |
| `planner --harness` | **[PhysicalRSI](https://mmlab.hk/research/PhysicalRSI)**（Self-Harness） | agent 生成/改写技能代码 + 达尔文选择 |

```
┌────────── 集内循环（in-episode）──────────┐
│  观测 → 分段执行 → 回执 → 判定 → (偏离)恢复 │
└────────────────┬─────────────────────────┘
                 │ 成功/失败证据
┌────────── 跨集循环（across-episode）──────┐
│  经验整合 ℛ → 经验库 → 复用前双重把关 → 下集 │
└───────────────────────────────────────────┘
```

- **执行回执**（`atoms._receipt`）：每个动作执行后读回真实关节角，判断"命令完成 ≠ 成功"。
- **集内恢复**（`planner.recover`）：三态判定（done/insufficient/deviation）+ 四动作恢复（relocalize/retract/re-approach/re-grasp）。
- **经验资源库**（`experience.py`）：版本化约束 + 运动参数 + 工具 + 观测 + 回执 + 结果。
- **Harness 改写**（`harness.py`）：deepseek 生成 `def skill(a, ctx)` 技能代码，失败后改写，ast 白名单校验（禁止危险调用），达尔文式保留。

详细设计见 [docs/loopros-rsi-design.md](docs/loopros-rsi-design.md)。

---

## 环境要求

两个 **conda 环境**（不能合并，因为 Python 版本冲突）：

| 环境 | Python | 用途 |
|---|---|---|
| `gr00t` | 3.10 | Cosmos 本地 VLM、GR00T VLA |
| `lerobot` | 3.12 | 主程序（lerobot 0.5.1 要求 ≥3.12） |

两个环境之间用 **localhost HTTP** 通信（端口 8766 / 8765）。

---

## 快速开始

```powershell
# 定义两个解释器
$py = "C:\Users\wlc\miniconda3\envs\lerobot\python.exe"
$gr = "C:\Users\wlc\miniconda3\envs\gr00t\python.exe"
cd so101-arm

# 1. 起本地 look 服务（终端 1，先跑）
& $gr -m so101arm.serve_vlm --port 8766

# 2. 看 LLM 排的序列（终端 2，不执行）
& $py -m so101arm.planner --test

# 3. 开环执行（先抬离桌面！急停在手）
& $py -m so101arm.planner --run
```

> 配置：复制 `config.example.json` → `config.json`，填好 COM 口和 API key 环境变量。

---

## 主要命令

```powershell
# ── 主流程（规划 + 执行）──
& $py -m so101arm.planner --test          # 只排序列
& $py -m so101arm.planner --run           # 开环执行
& $py -m so101arm.planner --run-rsi       # 闭环自改进（LoopROS：回执+恢复+经验复用）
& $py -m so101arm.planner --harness       # 代码改写（PhysicalRSI：agent 改写技能代码）

# ── 硬编码抓放 ──
& $py -m so101arm.agent_loop --move --check
& $py -m so101arm.agent_loop --step look / grasp / place / check

# ── 遥操作 ──
& $py -m so101arm.teleop                 # 键盘鼠标 UI
& $py -m so101arm.teleop_basic --seconds 15

# ── 示范采集 + 演示树 ──
& $py -m so101arm.record_demo --label "将红块放在黄块上"
& $py -m so101arm.demo_tree --latest

# ── 标定 ──
& $py -m so101arm.make_board             # 生成 A4 标定板
& $py -m so101arm.table_plane --setup    # 桌面平面标定
& $py -m so101arm.table_plane --verify   # 核验标定误差

# ── GR00T VLA（备用，端口 8765）──
& $gr -m so101arm.policy_groot --serve --port 8765

# ── 自检 ──
& $py -m so101arm.selftest
```

完整命令清单见 [docs/commands.md](docs/commands.md)（如已生成）。

---

## 目录结构

```
so101-arm/
├── so101arm/
│   ├── planner.py       主入口：look → deepseek 排序列 → 执行（含 --run-rsi / --harness）
│   ├── experience.py    经验资源库（跨集复用，ℛ + 𝒰）
│   ├── harness.py       技能代码改写（PhysicalRSI，ast 白名单校验）
│   ├── skills.py        look：VLM 找块 + CV 算角
│   ├── serve_vlm.py     本地 Cosmos-Reason2-2B 服务（/look，端口 8766）
│   ├── atoms.py         原子动作：move_xyz / wrist / roll / gripper / home
│   ├── hardware.py      串口连接、读状态、下发、限位
│   ├── kinematics.py    正逆解 + 标定模型（关节 ↔ 板坐标）
│   ├── camera.py        相机抓帧（后台线程无延迟）
│   ├── table_plane.py   像素 ↔ 桌面毫米（相机标定）
│   ├── board_frame.py   相机 → 机械臂板坐标固定修正
│   ├── verify.py        VLM + CV 放置判定
│   ├── agent_loop.py    硬编码抓放流程
│   ├── loop_ui.py       可视化 loop
│   ├── teleop.py / teleop_basic.py  遥操作
│   ├── record_demo.py / demo_recorder.py / demo_tree.py  示范采集 + 演示树
│   ├── policy_groot.py / policy_client.py  GR00T VLA（备用）
│   ├── make_board.py    生成 A4 标定板
│   └── selftest.py      不连硬件自检
├── config.example.json  配置模板（复制成 config.json）
├── runs/                标定 / 示范 / look 图（gitignore）
└── docs/                文档
```

---

## 配置说明

复制 `config.example.json` → `config.json`，改这几处：

| 字段 | 说明 |
|---|---|
| `robot.port` / `leader.port` | 从臂 / 主臂的 COM 口 |
| `vision.camera_index` | 俯视相机序号 |
| `judge.api_key_env` | 云端 VLM 的 API key 环境变量名 |
| `agent.z_fix` | Z 标定修正（模型高度 → 真实高度） |

**API key 只走环境变量，不要写进 config.json**（`.gitignore` 已排除 config.json）。

---

## 关键设计决策

1. **VLM 出意图、数值靠 CV/运动学**：位置 VLM 给，角度 CV 算，毫米单应变换，关节逆解。
2. **小模型感知、大模型规划**：Cosmos-2B 只做 look（2B 排序列会乱序/坏 JSON/死循环），规划交给 deepseek。
3. **两个 Python 版本走 HTTP**：gr00t 环境 3.10、lerobot 环境 3.12 无法合并。
4. **自进化靠"约束/经验/代码"，不靠微调**：基础模型权重固定，改进走 LoopROS（经验复用）或 PhysicalRSI（代码改写）两条闭环。

---

## 参考资料

- [LoopROS: A Deployable Embodied Recursive Self-Improvement Framework](https://arxiv.org/abs/2612.16642) — `--run-rsi` 的设计来源
- [PhysicalRSI 1.0: Recursive Self-Harness](https://mmlab.hk/research/PhysicalRSI) — `--harness` 的设计来源
- 相关论文/模型：Cosmos-Reason2、GR00T N1、deepseek、LeRobot（见 `docs/`）
- SO-ARM101 硬件：<https://github.com/TheRobotStudio/SO-ARM100>
- LeRobot：<https://github.com/huggingface/lerobot>

---

## License

待定（如开源，建议 MIT 或 Apache-2.0）。
