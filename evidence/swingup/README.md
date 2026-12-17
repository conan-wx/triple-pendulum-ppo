# 自然下垂起摆：仿真验收记录

这里记录的是 MuJoCo 仿真。[有横向推力的演示另列](../disturbance/README.md)。请勿将轨迹回放、CAD 图或控制器代码当作实机闭环证据。

[完整 68 秒仿真回放](tvlqr-swingup-direct-ppo-hold-uncut-full.mp4) · [低分辨率版](tvlqr-swingup-direct-ppo-hold-uncut-compact.mp4)

## 验收协议

- 精确下垂初态为 `qpos = [0, π, 0, 0]`、`qvel = [0, 0, 0, 0]`。第一项是小车位置，其余是相对角；三个杆均向下。算法从此状态自动施加水平驱动力。
- 每种工况评估精确下垂 1 次（种子 311100）与近下垂、零初速的扰动初态 8 次（311101–311108）。训练计划、末端控制器和评判规则在评估前固定。
- 主对比要求 15 s 内进入三杆绝对倾角 ±10° 的稳摆区，并连续保持至少 65 s，期间未越过轨道。观测每 10 ms 更新，验收独立读取每 2 ms 的仿真物理子步。
- 单独的严格标称试验使用 ±5° 容差，不能与下表的 ±10° 工况混算。
- 末端 LQR 和末端 PPO 两种模式均由离线轨迹优化与时变 LQR 完成起摆；PPO 只接管捕获后的稳摆。

## 严格标称试次，±5°、65 s

从精确下垂静止开始，离线规划和时变 LQR 完成起摆，到捕获区后用纯 PPO 权重稳摆。三根杆在 3.07 s 进入 ±5°，连续保持 65.0 s，至 68.07 s 结束。PPO 在 4.80 s 开始接管，持续约 63.27 s。这个结果只对应一个标称精确初态，不代表对时延鲁棒，也不是端到端 PPO 自主起摆。[评测摘要](nominal-exact-5deg-ppo/summary.json) · [试次记录](nominal-exact-5deg-ppo/episodes.csv) · [原始轨迹](nominal-exact-5deg-ppo/trajectory.csv.gz)。同一标称条件的 LQR 末段对照也通过，见[对照记录](nominal-exact-5deg-lqr/summary.json)。 同一 ±5° 标准还测了 1 个精确初态和 8 个近下垂初态（311100–311108），9/9 通过；每次均连续保持 65.0 s，末段 PPO 控制 63.27 s。[完整标称抽样](nominal-seeded-5deg-ppo/episodes.csv) · [摘要](nominal-seeded-5deg-ppo/summary.json)。

## 不启用时延补偿，±10°、65 s

| 工况 | 末段 LQR | 末段 PPO | 未通过原因 |
| --- | ---: | ---: | --- |
| 标称 | 9/9 | 9/9 | 无 |
| 黏性阻尼 ×1.5 | 9/9 | 9/9 | 无 |
| 20 ms 指令时延 | 0/9 | 0/9 | 全部试次达到小车行程上限 |
| 观测噪声 | 9/9 | 9/9 | 无 |
| 阻尼、时延、噪声叠加 | 0/9 | 0/9 | 全部试次达到小车行程上限 |

每组包含 1 次精确下垂初态和 8 次扰动初态。时延失败发生在起摆阶段，替换末段控制器没有解决这个问题。逐试次与摘要：[LQR](matrix-lqr-uncompensated/) · [PPO](matrix-ppo-uncompensated/)。

## 已知时延补偿对照

显式把 20 ms 已知时延交给预测补偿器。保持末段 LQR、其余设置和试次不变，结果如下：

| 工况 | 不补偿 | 已知时延补偿 |
| --- | ---: | ---: |
| [20 ms 指令时延](known-delay-latency/) | 0/9 | 9/9 |
| [阻尼、时延、噪声叠加](known-delay-combined/) | 0/9 | 9/9 |

精确下垂试次分别在 2.97 s 和 2.96 s 入带，均连续保持 65.0 s。没有测试未知或变化的时延、抖动或实物系统。复现：`python -m scripts.reproduce long-known-delay`。

归档保存 [标称起摆计划](checkpoints/swingup-plan-4p8s-seed0.npz)、`episodes.csv` 和 `summary.json`。完整逐步轨迹由[长测复现命令](../../docs/reproducibility.md#起摆与长时间稳摆独立协议)生成，视频为其中一个试次的回放。真实系统的传感器噪声、时延、摩擦与机械行程均未测量。

## 组合扰动复核：末段 PPO，±5°、连续 65 s

在黏性阻尼 ×1.5、观测噪声与固定 20 ms 指令延迟同时施加的情况下，起摆跟踪器使用预先标定的两步延迟补偿，末段仍由同一份直连 PPO 权重控制。固定测试批次的精确初态和 8 个扰动初态均通过（9/9）。精确初态 3.07 s 入带，连续 65.00 s，末段 PPO 控制 63.27 s。[摘要](strict-known-delay-combined-ppo/summary.json) · [逐次记录](strict-known-delay-combined-ppo/episodes.csv)。

```bash
python -m pendulum.acceptance --controller tracker \
  --checkpoint evidence/swingup/checkpoints/swingup-plan-4p8s-seed0.npz \
  --terminal-ppo evidence/sim/direct/policy/direct_262k_seed23.zip \
  --scenario combined --compensate-known-delay --variants 8 --seed 311100 \
  --angle-limit-deg 5 --hold-seconds 65 --output-dir runs/strict-known-delay-combined-ppo
```

这里明确把已知的固定时延交给补偿器，仍未证实未知时延、时延抖动、真实硬件或泛化至不同台架。
