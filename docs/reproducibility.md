# 复现仿真实验

这些命令都只运行仿真。仓库的实物目录包含设计和离线逻辑，不能用仿真结果替代实机试验。

## 三种复现方式

先按 [README](../README.md#安装与复现) 安装依赖，从仓库根目录运行：

| 命令 | 做什么 | 需要什么 |
| --- | --- | --- |
| `python -m scripts.reproduce baseline` | 重跑零控制与 LQR 基线，各 20 回合 | CPU，无需权重或渲染环境 |
| `python -m scripts.reproduce release-replay` | 使用仓库中的两份策略重跑原评测，含加倍初始扰动 | CPU；将两份权重及其 `.train.json` 保留在原目录 |
| `python -m scripts.reproduce reference` | 重训 262144 步纯 PPO、32768 步残差 PPO，再运行与上项一致的评测 | CPU；默认每个训练进程限制 PyTorch 为 1 线程 |

在任一命令后加 `--plan`，只列出完整子命令，不执行，也不创建目录。首次发布训练种子固定为 23；评估种子为 202700–202719，初态扰动倍率为 1 和 2。两种扰动仍从近直立开始。每回合最长 5 秒，三根杆的绝对倾角必须在 500 个采样点均不超过 10°，且未提前终止。加倍初始扰动不是外力推扰。

首次发布的两次 CPU 训练日志分别记录约 185 秒和 24 秒，合计约 3.5 分钟，不含安装或评估。这是当时环境中的测量值，机器、依赖版本和后台负载会改变用时。重训使用相同种子与参数，但跨系统、库版本的数值差异仍需通过结果核对，不以权重文件字节相等为验收条件。

## 输出、续跑与核对

- 默认输出在 `runs/reproduce-<模式>/`，可用 `--output-root runs/my-run` 给每次试验单独命名。这个目录不纳入版本控制。
- `manifest.json` 记录代码提交（若由 Git 检出）、相关源文件 SHA-256、依赖、执行命令、各步骤用时和输出文件 SHA-256。标准输出与错误保存在同目录的 `logs/`。各评测组的 `summary.json`、`episodes.csv`、`trajectory.csv` 可直接读取。
- 中断后使用原命令和同一输出目录，追加 `--resume`。只有输入、依赖和完整输出哈希相符的已完成步骤才会跳过。如果某步留下未验证文件，脚本保留原文件并拒绝覆盖；换新输出目录重跑。此恢复功能以完整步骤为单位，不会从未保存的训练进度继续。
- 比较时，先检查种子、初始扰动和通过标准一致，再比较逐回合指标和成功次数。已归档结果见 [首次发布仿真证据](../evidence/sim/README.md)。公开数字必须来自相应评测输出，不用 CI 的短程训练代替。
- 仅加载来源可信的 SB3 权重。视频只是所选回合的可视化；完整结果以原始日志和回合摘要为准。

## PPO 训练检查点

训练时间较长时，可直接为训练 CLI 增加 `--checkpoint-every 16384`。检查点在 PPO 完成 rollout 更新后写入，与输出同名的 `.checkpoints/` 目录保留版本和 `latest.json`。继续训练时指向这个目录或 `latest.json`，保持原训练种子、模式、残差增益和超参，使用新的 `--output`，并用 `--timesteps` 指定**额外**步数。例如：

```bash
python -m pendulum.train --mode direct --seed 23 --timesteps 65536 --checkpoint-every 16384 --output runs/checkpoint-demo.zip
python -m pendulum.train --mode direct --seed 23 --resume runs/checkpoint-demo.checkpoints --timesteps 65536 --checkpoint-every 16384 --output runs/checkpoint-demo-cont.zip
```

恢复会从保存的策略和优化器继续，环境会重新初始化并收集新 rollout，不能与不中断训练逐位比较。改变重置扰动或回合长度需显式启用 `--allow-env-change`，并把这一版本作为不同实验记录。

## 起摆与长时间稳摆：独立协议

```bash
python -m scripts.reproduce long --plan
python -m scripts.reproduce long
# 可选对照：同一起摆控制，在相同捕获条件下改用纯 PPO 权重稳摆
python -m scripts.reproduce long-ppo
# 可选对照：只重跑时延与叠加工况，并显式声明已标定的时延
python -m scripts.reproduce long-known-delay
```

1. **动作来源**：先用离线轨迹优化从自然下垂生成一条标称轨迹；在线使用时变 LQR 跟踪，进入捕获区后切换到稳摆控制。这个流程不是 PPO 自主学到的起摆策略，不能把混合控制结果写成纯 PPO 成绩。
2. **验收方式**：每种工况测 1 个精确下垂静止初态和 8 个小位置扰动、零初速的下垂初态。15 秒内进入稳摆范围，之后连续至少 65 秒，以 2 ms 物理子步检查，三杆相对竖直的绝对角均不超过 10°，小车未超行程。评判读取仿真真实状态；控制器只接收相应工况下的观测。报告标称、黏性阻尼增大（模拟黏性摩擦）、20 ms 执行延迟、观测噪声、三者叠加五组，分别列出成功、失败与失效位置；不从单个通过试次推断鲁棒性。阻尼倍率为 1.5；噪声标准差为小车位置 0.5 mm、小车速度 5 mm/s、各关节角 0.1°、各角速度 0.5°/s。这些是仿真设定，不是真机测量值。
3. **产物与耗时**：长测结果写入 `runs/reproduce-long/acceptance/`，包含逐试次表、摘要和压缩原始轨迹。最多 45 次、每次最多 80 秒仿真时间，共不超过 3600 秒仿真时间（100 Hz 时最多约 36 万个控制区间）。一次云端实测为规划约 4.6 秒、验收约 112 秒；墙钟耗时取决于硬件负载和日志压缩，以当次 `manifest.json` 为准。此流程不在 CI 中跑完整 45 次。命令退出码 0 表示评测完成并生成记录；不表示所有试次通过。
4. **规划阶段被打断**：如果已写出规划检查点，可运行 `python -m pendulum.swingup_plan --output runs/reproduce-long/policies/swingup-seed0.npz --seed 0 --knots 120 --block 4 --iterations 150 --resume`。规划完成后，用 `long --plan` 输出的验收命令单独运行（用新的输出目录保留旧记录）。如果要求保留整个计划的统一运行清单，从新的 `--output-root` 重跑长测。

### 用已归档策略复验严格标称试次

```bash
python -m pendulum.acceptance --controller tracker --checkpoint evidence/swingup/checkpoints/swingup-plan-4p8s-seed0.npz --terminal-ppo evidence/sim/direct/policy/direct_262k_seed23.zip --scenario nominal --variants 0 --seed 340001 --acquire-seconds 15 --hold-seconds 65 --angle-limit-deg 5 --output-dir runs/strict-nominal-ppo
```

这是与公开视频匹配的精确下垂试次；从 2 ms 仿真子步判断是否超过角度容差。改用 `--seed 311100 --variants 8` 和不同输出目录，即可复现另存的 1 个精确初态与 8 个扰动初态。要对比已知时延的补偿效果，使用同一评测和相同种子，仅对控制器增加 `--compensate-known-delay`。这项开关把已知时延交给控制器，不属于对未知时延的容错测试。

已归档标称 PPO 末段试次可完整回放（Linux + EGL）：

```bash
MUJOCO_GL=egl python -m scripts.render_swingup evidence/swingup/nominal-exact-5deg-ppo/trajectory.csv.gz evidence/swingup/nominal-exact-5deg-ppo/episodes.csv runs/swingup-demo.mp4 --seed 340001 --fps 24 --scale 2
```

这是从第一帧自然下垂到最后一帧的仿真回放，视频长度由帧率量化，计时指标使用仿真日志。
