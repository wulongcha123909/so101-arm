# 具身智能入门 + so101-arm 项目上手指南

> 写给刚接触机器人 / 具身智能的队友。
> 文末有**学习路径**和**参考资料**，建议按顺序看。

---

## 目录

- [第一部分：具身智能是什么](#第一部分具身智能是什么)
- [第二部分：核心概念（逐个拆解）](#第二部分核心概念逐个拆解)
- [第三部分：业内怎么做](#第三部分业内怎么做)
- [第四部分：本项目 so101-arm](#第四部分本项目-so101-arm)
- [第五部分：学习路径](#第五部分学习路径)
- [第六部分：参考资料](#第六部分参考资料)

---

# 第一部分：具身智能是什么

具身智能（Embodied Intelligence）= 有身体、能感知、能在物理世界里自己学着干活的 AI。**
它不是"聊天/画画"那种**离身智能**（只在数字世界里输入→输出），而是把 AI 装进一个**有传感器和执行器的身体**（机械臂、人形机器人、四足狗），在真实环境里"感知 → 决策 → 行动"。

## 三个特性

据[《面向人机物高效融合与协作的具身智能技术体系》](https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.250191.pdf)：

1. **具身性（embodiment）**：有物理身体（机械臂、传感器、移动平台），能感知（视觉/触觉）能动作（抓取/行走）。
2. **感知—行动闭环（perception-action loop）**：嵌入真实环境，实时处理动态、不确定的物理世界，而不是读预设数据集。
3. **主动交互学习**：通过和环境的持续交互来积累经验、自我进化。

## 核心闭环

据[中国信通院《具身智能白皮书》](http://www.caict.ac.cn/kxyj/qwfb/bps/202601/P020260130541978285206.pdf)，具身智能的核心是构建一个闭环：

```
感知 → 认知 → 决策 → 执行
  ↑                    │
  └────── 数据回流 ─────┘
```

而且它有个**数据飞轮**（越转越强）：

```
机器人部署到真实场景 → 执行任务时收集真实数据 → 数据喂给模型训练迭代
        ↑                                                    ↓
  更通用的模型 ← 部署到更多机器人 ← 收集更多高质量数据
```

> **这就是本项目"自进化"想法的来源**：让机器人一边干活一边攒数据、越用越聪明。

---

# 第二部分：核心概念

## 概念 1：三种学习范式（最基础，务必懂）

据[《Machine Learning for Robotics》](https://www.roboticscenter.ai/guides/machine-learning-for-robotics-beginners)：

| 范式 | 怎么学 | 数据需求 | 适合 | 缺点 |
|---|---|---|---|---|
| **经典控制**（PID/LQR/MPC） | 建模型、设计控制器 | 不要数据 | 精确建模的刚体、安全关键回路 | 接触密集操作很难建模 |
| **模仿学习（IL / 行为克隆）** | 看人示范（遥操作录像）学 | 每任务 50-500 条示范 | 有明确人类策略的抓取/装配 | 超不过示范者水平 |
| **强化学习（RL）** | 试错 + 最大化奖励 | 百万次试验（常在仿真） | 走路/跑步等动态任务 | 奖励难设计、样本低效 |

- 经典控制 = "我自己算出该怎么做"（本项目 `atoms.py` 的逆解就是这个）
- 模仿学习 = "看老师做一遍，我照抄"（`record_demo` 采示范 → 训练）
- 强化学习 = "瞎试，对了给糖，错了挨打"（Isaac Lab 里训练）

## 概念 2：Sim-to-Real（仿真到现实）

RL 要在真机上试百万次不现实（太慢、太危险），所以：

```
在仿真器（Isaac Sim/Lab）里大规模训练 → 迁移到真机
```

关键在于缩小"仿真和现实的差距"（sim-to-real gap），常用**域随机化**（仿真里故意加噪声，逼策略学得鲁棒）。

## 概念 3：大模型

据[《一文看懂机器人"大脑"》](http://mp.weixin.qq.com/s?__biz=MzIzNjI1Mjc0MA==&mid=2651731807&idx=2&sn=426663f2e1e91bb446471febe9cf3e1f)：

| 名词 | 全称 | 干什么 |
|---|---|---|
| **VLM** | 视觉-语言模型 | 看懂图 + 听懂话（GPT-4V、Qwen-VL 那类） |
| **VLA** | 视觉-语言-**动作**模型 | 在 VLM 上接"动作头"，直接输出动作 |
| **世界模型 / WMA** | 世界-动作模型 | 预测"动完之后世界会怎么变" |

**VLA 的结构**（现代主流，一句话）：

```
大型 VLM 骨干（理解者，慢、审慎）
      ↓ 把理解交给
小型动作专家（行动者，快、像本能）
      ↓
输出一小段动作序列（action chunk）
```

## 概念 4：双系统（大小脑）—— 本项目就是它的手工版

据 NVIDIA [GR00T N1](https://developer.nvidia.com/blog/building-generalist-humanoid-capabilities-with-nvidia-isaac-gr00t-n1-6-using-a-sim-to-real-workflow/) 和 [π0](https://raw.githubusercontent.com/MicroAGI-Labs/XPolicyLab/refs/heads/main/policy/Pi_0_Fast/openpi/README.md)：

```
System 2（大脑/慢思考） = VLM / LLM，负责"理解场景、分解任务"
System 1（小脑/快反射） = 扩散策略 / 动作专家，负责"实时出动作"
```

**关键**：本项目 `so101-arm` 的流水线就是**手工搭的双系统**：

| 你的项目 | 角色 | 对应 |
|---|---|---|
| `skills.look`（Cosmos 找块） | 感知 | System 2 的视觉 |
| `planner.plan`（deepseek 排序列） | 认知/决策 | System 2 的规划 |
| `atoms`（逆解） | 执行 | System 1（但用经典逆解，不是学习式） |

## 概念 5：六条技术路线

据[《六大具身路线详解》](https://www.shenlanxueyuan.com/news/detail/203)：

```
模块化规划 → 技能编排 → 模仿学习 → 强化学习 → VLA → 世界模型
   （老）                                    （新，当前热点）
```

过去十年，行业对"机器人该从什么里学"给出过六次答案，现在**VLA 和世界模型**是热点。

## 概念 6：递归自改进（RSI）—— 本项目的核心

机器人**不重新训练、不微调模型**，而是从失败中自我改进。两条路线：

| 路线 | 代表作 | 改什么 |
|---|---|---|
| **约束即策略** | [LoopROS](https://arxiv.org/abs/2612.16642) | 改"约束/经验"（执行回执 + 经验复用） |
| **Self-Harness** | [PhysicalRSI](https://mmlab.hk/research/PhysicalRSI) | 改"代码"（agent 改写技能代码 + 达尔文选择） |

本项目两条都实现了：`--run-rsi`（LoopROS 风格）+ `--harness`（PhysicalRSI 风格）。

---

# 第三部分：业内怎么做

## 国际

| 模型 | 团队 | 做法 |
|---|---|---|
| **π0 (pi-zero)** | Physical Intelligence | VLM(PaliGemma) + 流匹配动作头，~3B |
| **GR00T N1** | NVIDIA | 双系统（System 2 VLM + System 1 扩散策略） |
| **OpenVLA** | Stanford+DeepMind | LLaMA-2 7B + 离散动作 token，开源 |

## 国内

| 公司 | 路线 |
|---|---|
| **宇树** | 对纯 VLA 持怀疑，押注 **WMA（世界模型-动作）**，开源 UnifoLM-WMA |
| **逐际** | VLA（FluxVLA）+ 视频生成世界模型（VGM）+ 大脑 COSA 三线 |
| **众擎** | **WAM + VLA 融合**（EngineAI Awaken），2 小时部署、98% 成功率 |

## 共识

**"大小脑分离"是行业共识**：大脑（VLA/LLM/世界模型）负责认知，小脑（RL/模仿学习）负责运控。本项目就是它的"手工低配版"。

---

# 第四部分：本项目 so101-arm

## 硬件

**SO-101（SO-ARM101）**：低成本开源 6 轴桌面机械臂（LeRobot 社区）。本项目用主臂（leader，COM22）遥操作从臂（follower，COM24）。

## 软件流水线（先记住这一句）

```
相机拍照 → ① look 找块 → ② plan 排序列 → ③ exec 逆解开环 → ④ verify 判定
```

## 四个环节，各归一个模块

| 环节 | 模块 | 用什么模型/方法 | 干什么 |
|---|---|---|---|
| ① look | `skills.py` | **Cosmos-Reason2-2B**（本地 VLM）+ CV | 找块，出板坐标 + 角度 |
| ② plan | `planner.py` | **deepseek-chat**（云端 LLM） | 把"红块放黄块上"排成原语序列 |
| ③ exec | `atoms.py` | **经典逆运动学** | move_xyz/gripper/roll，开环执行 |
| ④ verify | `verify.py` | **VLM + CV**（不一致听 CV） | 判断放没放对 |

## 核心设计哲学

> **VLM 只出"意图"，数值不信任模型。**

- 物体精确位置 → CV算
- 物体信息 → VLM 给（"哪个块、在哪"）
- 旋转角 → CV 算（HSV 掩膜 + 最小外接矩形）
- 像素→毫米 → 单应标定（`table_plane`）
- 关节角 → 逆解（`kinematics`）

**为什么**：VLM 擅长语义（"这是红块"），不擅长精确算术（毫米/角度）。所以把"精确的活"全交给确定性算法。

## 自进化（递归自改进 RSI）

本项目核心亮点：基础模型权重固定，机器人从失败中自我改进。两条路线（命令行开关）：

| 命令 | 路线 | 机制 |
|---|---|---|
| `--run-rsi` | LoopROS（约束即策略） | 执行回执 + 集内恢复 + 跨集经验复用 |
| `--harness` | PhysicalRSI（Self-Harness） | agent 生成/改写技能代码 + 达尔文选择 |

- **执行回执**（`atoms._receipt`）：动作后读回真实关节角，判断"命令完成 ≠ 成功"。
- **经验资源库**（`experience.py`）：版本化约束 + 运动参数 + 工具 + 证据，复用前过"适用性 + 可行性"双重把关。
- **Harness 改写**（`harness.py`）：deepseek 生成技能代码，失败改写，ast 白名单校验（禁止危险调用）。

## 目录结构（简版）

```
so101-arm/
├── so101arm/
│   ├── planner.py       主入口（look→plan→exec）
│   ├── skills.py        look：VLM 找块 + CV 算角
│   ├── serve_vlm.py     本地 Cosmos 服务（端口 8766）
│   ├── atoms.py         原子动作（逆解执行）
│   ├── kinematics.py    正逆解 + 标定模型
│   ├── hardware.py      串口连接/限位
│   ├── camera.py        相机抓帧
│   ├── table_plane.py   像素↔毫米标定
│   ├── verify.py        放置判定
│   ├── agent_loop.py    硬编码抓放流程
│   ├── record_demo.py / demo_tree.py   示范采集 + 演示树
│   ├── policy_groot.py  GR00T VLA（备用，端口 8765）
│   └── ...
├── config.example.json  配置模板
├── runs/                标定/示范/图（gitignore）
└── docs/                文档
```

# 第五部分：参考资料

## 权威综述 / 白皮书

- [中国信通院《具身智能白皮书》](http://www.caict.ac.cn/kxyj/qwfb/bps/202601/P020260130541978285206.pdf)（国内权威，中文）
- [Robot Learning: A Tutorial（牛津 + HuggingFace）](https://browse-export.arxiv.org/pdf/2510.12403)（最佳入门教程，英文）
- [A survey of learning-based robot policy generation](https://www.sciencedirect.com/science/article/abs/pii/S0925231226030821)（IL/RL/生成式策略综述）

## 概念科普（中文，推荐新手）

- [一文看懂机器人"大脑"（理解者 vs 行动者）](http://mp.weixin.qq.com/s?__biz=MzIzNjI1Mjc0MA==&mid=2651731807&idx=2&sn=426663f2e1e91bb446471febe9cf3e1f)
- [六大具身路线详解（深蓝学院）](https://www.shenlanxueyuan.com/news/detail/203)
- [Xbotics 具身智能教程（21 讲，含 SO-101，MIT）](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-AI-Handbook)

## 模型 / 框架

- [Physical Intelligence openpi（π0 / π0-FAST / π0.5）](https://raw.githubusercontent.com/MicroAGI-Labs/XPolicyLab/refs/heads/main/policy/Pi_0_Fast/openpi/README.md)
- [NVIDIA GR00T N1.6（双系统 + sim-to-real）](https://developer.nvidia.com/blog/building-generalist-humanoid-capabilities-with-nvidia-isaac-gr00t-n1-6-using-a-sim-to-real-workflow/)
- [LeRobot（本项目依赖的机器人学习框架）](https://github.com/huggingface/lerobot)
- [SO-ARM101 硬件](https://github.com/TheRobotStudio/SO-ARM100)

## 递归自改进（RSI）

- [LoopROS: A Deployable Embodied Recursive Self-Improvement Framework](https://arxiv.org/abs/2612.16642) — `--run-rsi` 来源
- [PhysicalRSI 1.0: Recursive Self-Harness for Scaling Embodied Skills](https://mmlab.hk/research/PhysicalRSI) — `--harness` 来源
- [LoopROS 设计落地说明](loopros-rsi-design.md) — 本项目自进化设计的完整文档

## 本项目

- [README](../README.md)
- [命令清单](commands.md)
- [项目介绍（含设计决策）](project_intro.md)
