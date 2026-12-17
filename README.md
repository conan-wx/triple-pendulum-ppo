# 三阶倒立摆

小车沿导轨往返，带动三根串联的被动摆杆。起摆由离线轨迹规划和时变 LQR（线性二次调节器）完成，PPO 接手后负责稳摆。以下结果来自 MuJoCo 仿真，尚未搭建实机。

## 录像

| 内容 | 视频 | 记录 |
| --- | --- | --- |
| 结构、起摆和受力后的恢复 | [Blender 短片 · 31 秒 · 1080p](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/作品讲解/只推小车.mp4) | [画面对应的仿真数据与渲染方法](试验记录/作品讲解/README.md) |
| 小车受五次横向推力 | [24 秒 · 1080p](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/外力扰动/三阶倒立摆_五次外力扰动_24秒1080p.mp4) · [完整 84 秒 · 1080p](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/外力扰动/三阶倒立摆_外力扰动与恢复_完整1080p.mp4) | [每次施力和恢复的记录](试验记录/外力扰动/README.md) |
| 无外力起摆和稳摆 | [完整 68 秒 · 960×544](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/自动起摆/无外力起摆与稳摆完整版.mp4) · [低分辨率版](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/自动起摆/无外力起摆与稳摆简版.mp4) | [长时稳摆与扰动试验](试验记录/自动起摆/README.md) |
| 从近直立初态稳摆 | [LQR](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/近直立稳摆/线性反馈/线性反馈稳摆.mp4) · [直接 PPO](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/近直立稳摆/直接强化学习/直接强化学习稳摆.mp4) · [LQR 加 PPO 残差](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/近直立稳摆/残差强化学习/线性反馈加残差稳摆.mp4) | [近直立试验记录](试验记录/近直立稳摆/README.md) |

[![Blender 短片预览：三阶倒立摆起摆和受力恢复](试验记录/作品讲解/只推小车.webp)](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/作品讲解/只推小车.mp4)

## 仿真结果

- **无外力起摆。** 三杆从自然下垂、静止开始，在 3.07 秒进入竖直方向 ±5°，连续保持 65 秒。PPO 在第 4.80 秒接手；65 秒包含接手前已进入容差的时间。另测 8 个近下垂初态，连同标称初态共 9/9 通过。
- **五次横向推力。** 末次向右推 12 N、持续 0.40 秒，最大偏角为 11.52°。撤力 1.32 秒后，三杆回到 ±5°，继续保持 63.284 秒至仿真结束。
- **阻尼、指令时延和观测噪声。** 在 ±10°、65 秒标准下，未补偿的固定 20 ms 时延组和叠加工况均为 0/9。已知时延并启用预测补偿后，两组的 LQR 末段对照均为 9/9。另按 ±5° 标准复测叠加工况，启用同一已知时延补偿、末段用 PPO，结果为 9/9。

推力试验与阻尼、时延、噪声试验分开做。未测试未知或变化的时延，也没有实机闭环数据。数值与逐次记录见[长时稳摆试验](试验记录/自动起摆/README.md)及[外力试验](试验记录/外力扰动/README.md)。

## 模型与参数

[MuJoCo 模型](仿真程序/模型文件/三阶倒立摆.xml)为理想平面系统，摆杆长度依次为 0.34、0.28、0.22 m，不模拟碰撞。小车水平驱动力限制为 ±20 N；默认物理步长为 2 ms、控制周期为 10 ms。观测包含小车位置、三关节的相对角及它们的速度。三杆相对竖直的角度分别由第一关节角、前两关节角之和、三个关节角之和得到。[模型与评测参考](说明文档/技术资料.md)。

## 复现

在 Linux、Python 3.12 和 CPU 环境下：

```bash
git clone https://github.com/conan-wx/triple-pendulum-ppo.git
cd triple-pendulum-ppo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r 依赖清单.txt
python -m unittest discover -s 自动测试 -v
python -m unittest discover -s 台架设计/电气与控制 -v
```

在 Windows PowerShell 中可用 `py -3.12 -m venv .venv` 创建环境，后续以 `.\.venv\Scripts\python.exe` 代替 `python`。

```bash
python -m 复现工具.复现实验 baseline
python -m 复现工具.复现实验 release-replay
python -m 复现工具.复现实验 long-ppo --plan
python -m 仿真程序.外力扰动演示 --skip-video --output-dir runs/外力扰动
```

`long-ppo` 的 `--plan` 只打印计划，去掉后执行。训练、回放和验收参数见[复现实验说明](说明文档/复现实验说明.md)。

## 台架设计

[台架操作单](台架设计/台架操作单.md) · [机械图与装配](台架设计/机械结构/README.md) · [逐针接线](台架设计/电气与控制/逐针接线.md) · [固件](控制板固件/README.md) · [预算](台架设计/三档预算.md) · [实机验收](说明文档/仿真与实机验收.md)

台架图纸杆长为 160、130、100 mm，和仿真模型不同。尚未采购、装配或上电验证。装配后应按实测参数建模并先核对急停、限位和零位；仓库里的仿真权重不能直接用于台架。
