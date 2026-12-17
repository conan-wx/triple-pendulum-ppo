# 三阶倒立摆：MuJoCo 仿真与 PPO 控制

单轴小车带动三根串联摆杆。控制器只能向小车施加水平驱动力，三根摆杆的关节均不直接驱动。本项目研究从小扰动初态开始的**近直立稳摆**，不包含从自然下垂状态自动起摆。

## 项目状态

| 内容 | 验证范围 |
| --- | --- |
| MuJoCo 仿真 | 仓库提供模型、PPO 训练、基线和评测工具。稳摆结论需对应实际评测记录。 |
| 实物设计 | [机械布置和物料表](hardware/mechanical/README.md)与[电控边界](hardware/control/README.md)用于台架选型和打样。 |
| 实机闭环 | 尚无实际装配与稳摆记录。仿真视频和 CAD 渲染均不作为实机证据。 |

## 仿真模型

- **机构**：三段杆长分别为 0.34、0.28、0.22 m，模型为理想平面系统，不模拟碰撞。参数见 [MuJoCo 模型](pendulum/assets/triple_pendulum.xml)。
- **观测量**：8 维原始状态 `[x, q1, q2, q3, ẋ, q̇1, q̇2, q̇3]`。位置和速度用 m、m/s，关节角和角速度用 rad、rad/s。三段关节角是相对角，杆相对竖直方向的角度依次是 `q1`、`q1 + q2`、`q1 + q2 + q3`。
- **动作和时间步长**：一维归一化动作 `[-1, 1]` 对应水平驱动力 ±20 N。物理步长 2 ms，每 5 步更新一次控制量（默认 100 Hz）。回合最长 500 次控制更新（5 s）；小车偏离原点超过 0.80 m 或任一杆绝对倾角超过 35° 时提前结束。这些是仿真条件，不能直接当作真机参数。机械参考台架的杆长为 160/130/100 mm、暂定软件行程为 ±180 mm，与仿真不同；必须按实测重新建模和验证，仓库权重不得直接接入该台架。

## 安装与复现

以下命令从仓库根目录运行，使用 Python 3.12 和 CPU。Linux 云端终端：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m unittest discover -s hardware/control -v
```

在 Windows PowerShell 中可用 `py -3.12 -m venv .venv` 建环境，再把后续命令里的 `python` 写成 `.\.venv\Scripts\python.exe`，无需激活环境。

### 先检查训练和评测能否跑通

```bash
python -m pendulum.train --mode direct --timesteps 1024 --n-envs 2 --n-steps 128 --seed 23 --output runs/smoke.zip
python -m pendulum.evaluate --controller ppo --checkpoint runs/smoke.zip --episodes 2 --seed 2027 --output-dir runs/smoke-eval
```

冒烟测试只检查能否生成权重、加载权重和写出评测记录。即使成功执行，也不代表这份权重已经学会稳摆。

### 训练并分别评估两种 PPO 控制

```bash
python -m pendulum.train --mode direct --timesteps 100000 --seed 23 --output runs/direct.zip
python -m pendulum.train --mode residual --residual-gain 0.25 --timesteps 100000 --seed 23 --output runs/residual.zip

python -m pendulum.evaluate --controller zero --episodes 20 --seed 202700 --output-dir runs/eval-zero
python -m pendulum.evaluate --controller lqr --episodes 20 --seed 202700 --output-dir runs/eval-lqr
python -m pendulum.evaluate --controller ppo --checkpoint runs/direct.zip --episodes 20 --seed 202700 --output-dir runs/eval-direct
python -m pendulum.evaluate --controller ppo --checkpoint runs/residual.zip --episodes 20 --seed 202700 --output-dir runs/eval-residual
```

- `direct`：PPO 直接输出控制动作，不叠加 LQR。
- `residual`：LQR（线性二次调节器）给出基础动作，PPO 学习在该动作上的修正量。这是 **LQR + PPO**，应与纯 PPO 分开报告。
- 迁移策略时，请同时保留 `.zip` 与同名 `.train.json`；评测默认从后者识别控制模式和残差增益。评测目录包含 `summary.json`、`episodes.csv`、`trajectory.csv`；无图形界面的环境也可运行。比较控制器时，保持评测种子、初始扰动和稳摆标准一致。默认通过标准为：完整运行 5 s，且三个杆相对竖直方向的绝对倾角在全部 500 个采样步内均不超过 10°。仅加载来源可信的策略文件。

### 验证记录

本次的逐回合指标、训练配置与仿真回放见 [云端仿真证据](evidence/sim/README.md)。

### 查看一条仿真轨迹

Linux 有 EGL 渲染支持时，可把评测轨迹中的第 1 回合回放成视频：

```bash
MUJOCO_GL=egl python -m scripts.render_mujoco runs/eval-lqr/trajectory.csv runs/lqr-simulation.mp4 --episode 1 --controller LQR
```

视频来自 MuJoCo 轨迹回放，只代表所选回合。比较控制效果请查看全部回合评测结果。

## 实物验收

台架确认方向、零位、限位和急停后，建议从单杆、双杆逐步调试到三杆。软件侧提供[执行许可门控与离线回放](hardware/control/README.md)，不含实际电机驱动或安全回路。实机阶段按[证据与验收规则](docs/evidence.md)保存同一次试验的连续实拍、同步遥测和控制器版本，并保留失败试次。手扶至直立后释放得到的结果，只计为直立附近稳摆。

接口文档和评估方法见[技术参考](docs/technical-references.md)。

## 公开发布进度

本提交发布已验证的近直立稳摆基线、初步机械设计与离线门控。自动起摆、长时稳摆、鲁棒性矩阵和硬件参考固件在后续提交中单列。机械图为未制造的参考设计，不是验收通过的真机。部分大体积逐步日志不随本阶段提交；可按评测命令重建。
