# 三阶倒立摆

一台小车只能左右走。车上的三根摆杆首尾相连，关节上没有电机。让它们从自然下垂摆到头顶，靠的是小车每一次加速和换向。

## 作品短片

https://github.com/user-attachments/assets/f1b6ab94-ca0d-4d6c-b94c-e5e4f979c4eb

[下载《三根摆杆怎么立起来》（MP4）](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/作品讲解/三根摆杆怎么立起来.mp4) · [84 秒仿真原片](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/外力扰动/三阶倒立摆_外力扰动与恢复_完整1080p.mp4) · [Blender 场景和制作说明](试验记录/作品讲解/README.md) · [五次推力的逐次记录](试验记录/外力扰动/README.md)

## 小车怎么接住三根杆

起摆先算小车的往返轨迹，再用时变 LQR 修正偏差。标称试验里，三根杆在第 3.07 秒进入竖直方向 ±5°，第 4.80 秒才由 PPO 接手。两段控制各负责一件事：前一段把杆摆上去，后一段在杆要倒时挪动小车。

再给小车五次左右交替的推力。最后一次向右推 12 牛，持续 0.40 秒，三根杆中偏得最多的一根到了 11.52°。撤力 1.32 秒后，三根杆都回到 ±5° 内，此后 63.28 秒没有越出这个范围。

影片里的机构是 Blender 渲染，摆杆运动取自 MuJoCo 仿真记录。台架有[机械图](台架设计/机械结构/README.md)和[接线图](台架设计/电气与控制/README.md)，还没有装成实物。

## 仿真模型

- **机构**：三段杆长分别为 0.34、0.28、0.22 m，模型为理想平面系统，不模拟碰撞。参数见 [MuJoCo 模型](仿真程序/模型文件/三阶倒立摆.xml)。
- **观测量**：8 维原始状态 `[x, q1, q2, q3, ẋ, q̇1, q̇2, q̇3]`。位置和速度用 m、m/s，关节角和角速度用 rad、rad/s。三段关节角是相对角，杆相对竖直方向的角度依次是 `q1`、`q1 + q2`、`q1 + q2 + q3`。
- **动作和时间步长**：一维归一化动作 `[-1, 1]` 对应水平驱动力 ±20 N。物理步长 2 ms，每 5 步更新一次控制量（默认 100 Hz）。回合最长 500 次控制更新（5 s）；小车偏离原点超过 0.80 m 或任一杆绝对倾角超过 35° 时提前结束。以上回合终止条件用于近直立试验。台架设计的杆长为 160/130/100 mm，暂定软件行程为 ±180 mm。两套参数不同，先按实测重建模型并验证，不能直接在台架上运行仓库里的权重。

## 安装与复现

下面以 Linux、Python 3.12 和 CPU 为例。已下载仓库时，从项目根目录执行第三行起的命令。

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

在 Windows PowerShell 中可用 `py -3.12 -m venv .venv` 建环境，再把后续命令里的 `python` 写成 `.\.venv\Scripts\python.exe`，无需激活环境。

### 测试训练与评测命令

```bash
python -m 仿真程序.策略训练 --mode direct --timesteps 1024 --n-envs 2 --n-steps 128 --seed 23 --output runs/smoke.zip
python -m 仿真程序.稳摆评测 --controller ppo --checkpoint runs/smoke.zip --episodes 2 --seed 2027 --output-dir runs/smoke-eval
```

这组短测只核对权重能否保存、加载，以及评测表能否生成。稳摆结果看下面的正式评测。

### 重跑基线、复测权重或从头训练

```bash
python -m 复现工具.复现实验 baseline
python -m 复现工具.复现实验 release-replay
# 可选：以记录中的完整训练配置从头训练
python -m 复现工具.复现实验 reference
```

- `direct`：PPO 直接输出控制动作，不叠加 LQR。
- `residual`：LQR（线性二次调节器）给出基础动作，PPO 学习在该动作上的修正量。评测表记为 **LQR + PPO**。
- 迁移策略时，请同时保留 `.zip` 与同名 `.train.json`；评测默认从后者识别控制模式和残差增益。评测目录包含 `评测摘要.json`、`逐次结果.csv`、`逐步轨迹.csv`；无图形界面的环境也可运行。比较控制器时，保持评测种子、初始扰动和稳摆标准一致。默认通过标准：完整运行 5 s，且 500 步中三根杆相对竖直方向的倾角均在 ±10° 内。仅加载来源可信的策略文件。

完整参数、输出、用时与续跑方式见[复现实验说明](说明文档/复现实验说明.md)。

### 近直立稳摆记录

[近直立仿真记录](试验记录/近直立稳摆/README.md)收录每个回合的指标、对应训练配置和回放。

### 查看一条仿真轨迹

Linux 有 EGL 渲染支持时，可把评测轨迹中的第 1 回合回放成视频：

```bash
MUJOCO_GL=egl python -m 复现工具.渲染稳摆 runs/reproduce-baseline/lqr/逐步轨迹.csv runs/线性反馈稳摆.mp4 --episode 1 --controller LQR
```

这条视频回放第 1 回合。比较控制器时，请看全部回合的评测表。

## 自然下垂起摆与长时间稳摆

在标称仿真中，三根杆从自然下垂、静止开始。小车在 3.07 s 时将三根杆带到竖直方向 ±5° 内，并连续保持 65 s；PPO 在 4.80 s 接手稳摆。另测了 20 ms 指令时延，以及阻尼、时延和噪声同时存在的工况。两组未补偿时均为 0/9；用 LQR 稳摆并按已知时延补偿后，两组均为 9/9。[无外力的标称对照](试验记录/自动起摆/无外力起摆与稳摆完整版.mp4) · [逐试次仿真证据](试验记录/自动起摆/README.md)。

`python -m 复现工具.复现实验 long --plan` 列出规划和独立长测命令；去掉 `--plan` 执行。`long-ppo` 将末段稳摆换成 PPO，起摆仍由轨迹优化和时变 LQR 完成。[起摆长测协议与恢复方式](说明文档/复现实验说明.md#起摆与长时间稳摆独立协议)。

## 实物验收

打样先看[现场操作单](台架设计/台架操作单.md)。配套资料：[R1 装配与校准](台架设计/机械结构/机械询价和装配.md)、[电气接线](台架设计/电气与控制/逐针接线.md)、[Pico 固件](控制板固件/README.md)及[三档人民币采购预算](台架设计/三档预算.md)。表内金额是估算，目前未采购。台架未装配，固件未上电验证。

先核对运动方向、零位、限位和急停，再按单杆、双杆、三杆顺序调试。[离线安全检查与回放](台架设计/电气与控制/README.md)不会驱动电机，也不能替代硬件急停。实机试验按[记录与验收要求](说明文档/仿真与实机验收.md)保存同一次试验的连续实拍、同步遥测、控制器版本和失败记录。手扶至直立再释放的试验只计稳摆。

接口文档和评估方法见[技术参考](说明文档/技术资料.md)。
