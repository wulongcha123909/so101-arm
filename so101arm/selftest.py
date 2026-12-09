"""不连硬件，验证原子动作：插值曲线、移动到位、动作序列。

    python -m so101arm.selftest
"""

from __future__ import annotations

import math

import numpy as np

import so101arm.atoms as A

_ok = _fail = 0


def chk(name: str, cond: bool, extra: str = "") -> None:
    global _ok, _fail
    if cond:
        _ok += 1
        print(f"  ✅ {name} {extra}")
    else:
        _fail += 1
        print(f"  ❌ {name} {extra}")


class FakeArm:
    """假舵机：记录每条指令，状态返回最后一次下发值。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cur = {"shoulder_pan": 0.0, "shoulder_lift": -10.0, "elbow_flex": 20.0,
                    "wrist_flex": 79.0, "wrist_roll": 0.0, "gripper": 45.0}
        self.sent: list[dict] = []

    def connect(self):
        return self

    def disconnect(self):
        pass

    def state(self):
        return dict(self.cur)


class FakeDriver:
    def __init__(self, arm):
        self.arm = arm

    def state(self):
        return dict(self.arm.cur)

    def send(self, target, note=""):
        self.arm.sent.append(dict(target))
        self.arm.cur.update({k: float(v) for k, v in target.items()})
        return dict(target)

    def send_raw(self, target):
        return self.send(target)


def main() -> int:
    print("so101arm 自检")
    print("=" * 62)
    A.Arm, A.Driver = FakeArm, FakeDriver

    print("\n[1] 余弦缓动")
    chk("ease(0)=0", abs(A.ease(0)) < 1e-9)
    chk("ease(1)=1", abs(A.ease(1) - 1) < 1e-9)
    chk("ease(0.5)=0.5", abs(A.ease(0.5) - 0.5) < 1e-9)
    steps = [A.ease(i / 20) - A.ease((i - 1) / 20) for i in range(1, 21)]
    chk("两端慢中间快", steps[0] < steps[10] and steps[-1] < steps[10],
        f"首 {steps[0]:.4f} 中 {steps[10]:.4f} 末 {steps[-1]:.4f}")

    print("\n[2] move_xyz")
    a = A.Atoms()
    a.arm = FakeArm(a.cfg)
    a.drv = FakeDriver(a.arm)
    n0 = len(a.arm.sent)
    a.move_xyz(30.0, 40.0, 60.0, speed=90.0)
    cmd = a.arm.sent[n0:]
    chk("有连续下发", len(cmd) > 8, f"{len(cmd)} 条")
    chk("每条都是 6 关节", all(len(c) == 6 for c in cmd))
    chk("最后一条等于当前（精确收尾）",
        abs(cmd[-1]["elbow_flex"] - a.arm.cur["elbow_flex"]) < 1e-6)
    tcp = a.tcp()
    chk("TCP 有限", all(math.isfinite(v) for v in tcp),
        str(tuple(round(v, 1) for v in tcp)))

    print("\n[3] wrist / roll / gripper / home")
    a.wrist(60.0)
    chk("wrist 到达 60°", abs(a.arm.cur["wrist_flex"] - 60.0) < 0.5)
    n0 = len(a.arm.sent)
    a.roll(88.0)
    chk("roll 有下发", len(a.arm.sent) > n0)
    chk("roll 在限位内", -207 <= a.arm.cur["wrist_roll"] <= 207,
        f"{a.arm.cur['wrist_roll']:.1f}°")
    a.gripper(open=False)
    chk("合爪到夹持角", abs(a.arm.cur["gripper"] - a.close_deg) < 0.5,
        f"{a.arm.cur['gripper']:.1f}°")
    a.gripper(open=True)
    chk("张爪到张开角", abs(a.arm.cur["gripper"] - a.open_deg) < 0.5)
    a.home()
    rest = a.rest
    chk("归位回休息位",
        all(abs(a.arm.cur[k] - rest[k]) < 0.6 for k in
            ("shoulder_pan", "shoulder_lift", "elbow_flex")),
        f"lift={a.arm.cur['shoulder_lift']:.1f} elbow={a.arm.cur['elbow_flex']:.1f}")

    print(f"\n{'-' * 62}\n{_ok}/{_ok + _fail} 项通过\n")
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
