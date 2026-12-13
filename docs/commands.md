# 命令清单

先定义两个解释器：

```powershell
$py = "C:\Users\wlc\miniconda3\envs\lerobot\python.exe"   # Python 3.12（主程序）
$gr = "C:\Users\wlc\miniconda3\envs\gr00t\python.exe"     # Python 3.10（Cosmos / GR00T）
cd C:\Users\wlc\Documents\deepseek-harness\default-workspace\so101-arm
```

## 一、智能体服务（常驻后台）

```powershell
# Cosmos 本地 VLM（look）
& $gr -m so101arm.serve_vlm --port 8766

# GR00T VLA（备用，先停 8766 再起以省显存）
& $gr -m so101arm.policy_groot --serve --port 8765 --model C:\Users\wlc\models\robocurve-so101 --front-cam 1 --wrist-cam 0
```

## 二、主流程

```powershell
& $py -m so101arm.planner --test        # 只排序列
& $py -m so101arm.planner --run         # 开环执行
& $py -m so101arm.planner --run-rsi     # 闭环自改进（LoopROS：回执+恢复+经验复用）
& $py -m so101arm.planner --harness     # 代码改写（PhysicalRSI：agent 改写技能代码）
```

## 三、硬编码抓放

```powershell
& $py -m so101arm.agent_loop --move --check
& $py -m so101arm.agent_loop --step look
& $py -m so101arm.agent_loop --step grasp --color red --move
& $py -m so101arm.agent_loop --step place --color yellow --move
```

## 四、遥操作

```powershell
& $py -m so101arm.teleop
& $py -m so101arm.teleop --mock
& $py -m so101arm.teleop_basic --seconds 15
```

## 五、示范采集 + 演示树

```powershell
& $py -m so101arm.record_demo --label "将红块放在黄块上"
& $py -m so101arm.record_demo --label "xxx" --wrist-camera 2
& $py -m so101arm.demo_tree --latest
& $py -m so101arm.demo_tree runs/demos/20261127-161850 --json
```

## 六、标定

```powershell
& $py -m so101arm.make_board
& $py -m so101arm.table_plane --setup
& $py -m so101arm.table_plane --verify
& $py -m so101arm.table_plane --measure 200,300,400,300 --truth 78.0
& $py -m so101arm.table_plane --click-coord
& $py -m so101arm.table_plane --map runs/calib/board_map.jpg
```

## 七、GR00T VLA（备用）

```powershell
& $gr -m so101arm.policy_groot --dry --state "0,-10,20,70,0,45" --front-cam 1 --wrist-cam 0
& $gr -m so101arm.policy_groot --dump-config
& $py -m so101arm.policy_client --dry
```

## 八、自检

```powershell
& $py -m so101arm.selftest
```
