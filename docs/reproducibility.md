# 复现仿真实验

以下命令不连接台架，只运行仿真。

## 复现近直立稳摆

先[安装依赖](../README.md#安装与复现)，再从仓库根目录运行：

| 命令 | 运行内容 | 所需条件 |
| --- | --- | --- |
| `python -m scripts.reproduce baseline` | 重跑零控制与 LQR 基线，各 20 回合 | CPU，无需权重或渲染环境 |
| `python -m scripts.reproduce release-replay` | 使用仓库中的两份策略重跑原评测，含加倍初始扰动 | CPU；将两份权重及其 `.train.json` 保留在原目录 |
| `python -m scripts.reproduce reference` | 重训 262144 步纯 PPO、32768 步残差 PPO，再运行与上项一致的评测 | CPU；默认每个训练进程限制 PyTorch 为 1 线程 |

在任一命令后加 `--plan`，只列出完整子命令，不执行，也不创建目录。首次发布训练种子固定为 23；评估种子为 202700–202719，初态扰动倍率为 1 和 2。两种扰动仍从近直立开始。每回合最长 5 秒，三根杆的绝对倾角必须在 500 个采样点均不超过 10°，且未提前终止。加倍初始扰动不是外力推扰。

首次发布的两次 CPU 训练日志分别记录约 185 秒和 24 秒，合计约 3.5 分钟，不含安装或评估。不同电脑和依赖版本的耗时会有差别。重训按相同种子和参数运行，用评测结果比较，无需让权重文件逐字节相同。

## 输出、续跑与核对

- 默认输出在 `runs/reproduce-<模式>/`，可用 `--output-root runs/my-run` 给每次试验单独命名。这个目录不纳入版本控制。
- `manifest.json` 记录代码提交（若由 Git 检出）、相关源文件 SHA-256、依赖、执行命令、各步骤用时和输出文件 SHA-256。标准输出与错误保存在同目录的 `logs/`。各评测组的 `summary.json`、`episodes.csv`、`trajectory.csv` 可直接读取。
- 中断后，在原命令上加 `--resume` 并继续使用原输出目录。输入、依赖和输出文件哈希都一致时，脚本才会跳过已完成的步骤。如果某步留下未验证文件，脚本保留原文件并拒绝覆盖；换新输出目录重跑。它按完整步骤续跑，不能恢复未保存的训练进度。
- 比较时，先检查种子、初始扰动和通过标准一致，再比较逐回合指标和成功次数。已归档结果见 [首次发布仿真证据](../evidence/sim/README.md)。填写结果时查对应评测输出，持续集成中的短测只用于检查程序。
- 仅加载来源可信的 SB3 权重。视频只回放一个回合；完整结果看轨迹日志和逐回合摘要。

## 保存训练断点与续训

训练时可加 `--checkpoint-every 16384`。检查点在 PPO 更新完一批采样轨迹后写入，与输出同名的 `.checkpoints/` 目录保留版本和 `latest.json`。继续训练时指向这个目录或 `latest.json`，沿用原训练种子、模式、残差增益和超参数，使用新的 `--output`，并用 `--timesteps` 指定**额外**步数。例如：

```bash
python -m pendulum.train --mode direct --seed 23 --timesteps 65536 --checkpoint-every 16384 --output runs/checkpoint-demo.zip
python -m pendulum.train --mode direct --seed 23 --resume runs/checkpoint-demo.checkpoints --timesteps 65536 --checkpoint-every 16384 --output runs/checkpoint-demo-cont.zip
```

续训会载入策略和优化器，但环境会重新初始化，再采集一批轨迹。因此，续训和不中断训练的权重不必逐位相同。如需改动初始扰动或回合长度，加 `--allow-env-change` 并另记一组实验。

## 起摆与长时间稳摆：独立协议

```bash
python -m scripts.reproduce long --plan
python -m scripts.reproduce long
# 可选对照：同一起摆控制，在相同捕获条件下改用纯 PPO 权重稳摆
python -m scripts.reproduce long-ppo
# 可选对照：只重跑时延与叠加工况，并显式声明已标定的时延
python -m scripts.reproduce long-known-delay
```

1. **控制顺序**：先离线计算从自然下垂开始的起摆轨迹，再用时变 LQR 跟踪。进入捕获区后才切到 LQR 或 PPO 稳摆。选 PPO 时，它只负责末段稳摆。
2. **验收方式**：每种工况测 1 个精确下垂静止初态和 8 个小位置扰动、零初速的下垂初态。15 秒内进入稳摆范围，之后连续至少 65 秒，以 2 ms 物理子步检查，三杆相对竖直的绝对角均不超过 10°，小车未超行程。评判读取仿真真实状态；控制器只接收相应工况下的观测。报告标称、黏性阻尼增大（模拟黏性摩擦）、20 ms 执行延迟、观测噪声、三者叠加五组，分别列出成功、失败与失效位置；不从单个通过试次推断鲁棒性。阻尼倍率为 1.5；噪声标准差为小车位置 0.5 mm、小车速度 5 mm/s、各关节角 0.1°、各角速度 0.5°/s。这些是仿真设定，不是真机测量值。
3. **输出与耗时**：长测结果写入 `runs/reproduce-long/acceptance/`，包含逐试次表、摘要和压缩原始轨迹。最多 45 次、每次最多 80 秒仿真时间，共不超过 3600 秒仿真时间（100 Hz 时最多约 36 万个控制区间）。一次云端实测为规划约 4.6 秒、验收约 112 秒；实际运行时间记在当次 `manifest.json`，随机器负载和日志压缩变化。持续集成不跑完整 45 次。命令退出码为 0 时，仍需看评测表才能知道通过了哪些试次。
4. **规划阶段被打断**：如果已写出规划检查点，可运行 `python -m pendulum.swingup_plan --output runs/reproduce-long/policies/swingup-seed0.npz --seed 0 --knots 120 --block 4 --iterations 150 --resume`。规划完成后，用 `long --plan` 输出的验收命令单独运行（用新的输出目录保留旧记录）。如需把规划和评测写进同一份清单，指定新的 `--output-root` 后重跑。

### 复验标称工况下的五度试次

```bash
python -m pendulum.acceptance --controller tracker --checkpoint evidence/swingup/checkpoints/swingup-plan-4p8s-seed0.npz --terminal-ppo evidence/sim/direct/policy/direct_262k_seed23.zip --scenario nominal --variants 0 --seed 340001 --acquire-seconds 15 --hold-seconds 65 --angle-limit-deg 5 --output-dir runs/strict-nominal-ppo
```

这是与公开视频匹配的精确下垂试次；从 2 ms 仿真子步判断是否超过角度容差。改用 `--seed 311100 --variants 8` 和不同输出目录，即可复现另存的 1 个精确初态与 8 个扰动初态。要对比已知时延的补偿效果，使用同一评测和相同种子，仅对控制器增加 `--compensate-known-delay`。这项开关把已知时延交给控制器，不属于对未知时延的容错测试。

已归档标称 PPO 末段试次可完整回放（Linux + EGL）：

```bash
MUJOCO_GL=egl python -m scripts.render_swingup evidence/swingup/nominal-exact-5deg-ppo/trajectory.csv.gz evidence/swingup/nominal-exact-5deg-ppo/episodes.csv runs/swingup-demo.mp4 --seed 340001 --fps 24 --scale 2
```

视频从自然下垂录到最后一个仿真状态。稳摆时间以仿真日志为准，不按视频长度计。
