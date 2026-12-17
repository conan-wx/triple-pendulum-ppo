# Pico H 固件（仅工程参考，尚未刷写）

这是真实 RP2040 的 GPIO/IRQ、定时器、PWM、USB CDC 和看门狗源代码。默认镜像**只读遥测，不能驱动电机**：CMake 的 `TD_BENCH_JOG=OFF`，且 `calibration.h` 的 `TD_VERIFIED_CALIBRATION=0`。即使收到 `ARM`，也不会升高 SLEEP、输出非零 PWM 或驱动外部监测心跳。板还未接入、时延未实测、装配/认证未做。详见[针脚、设备、线束与动力隔离](../hardware/control/WIRING.md)。

## 从项目根目录编译

Linux 准备 CMake、Ninja、Arm GNU Toolchain 和 Raspberry Pi Pico SDK 2.2.0（含 `lib/tinyusb` 子模块），将 SDK 路径设置给 `PICO_SDK_PATH`：

```sh
cmake -S firmware -B /tmp/triple-pico-build -G Ninja -DPICO_BOARD=pico
cmake --build /tmp/triple-pico-build
cc -std=c11 -Wall -Wextra -Werror firmware/gate_core.c firmware/test_gate.c -lm -o /tmp/triple-gate-test
/tmp/triple-gate-test
```

参见[实际构建与测试记录](BUILD-VERIFICATION.md)。预期产物为 `triple_pendulum_pico.uf2` 与 `.elf`。仅编译不需要 USB 设备，更不需要动力电源。C 主机测试是故障逻辑证明之一，不证明 GPIO、电线、安全设备或实际闭环有效。实际烧录、上电和打样由现场工作人员执行；本指南不要求烧录或接通动力。SDK 官方文档：[C/C++ SDK](https://www.raspberrypi.com/documentation/microcontrollers/c_sdk.html)。

## 遥测、接口与约束

- GP2–GP9 双边沿中断读取同一 GPIO 银行；四通道 1 kHz 快照，先展开角度再用差分与约 20 ms 低通估速度。对同脚双边沿积压或两位跳变标错；完整漏掉一周期、断线保持静止、机械打滑等不可单凭增量编码检测。高脉冲率、串口压力时的误计数与实际周期必须用信号源和示波器验证。100 ms 片上看门狗不替代外部门锁/急停/硬限位。仅在现场验收后另行生成的试车配置中，GP16 才给外部监测器约 100 Hz 心跳，错误后停跳；出厂默认遥测构建的 GP16 恒低。
- USB 每 50 ms 一行 CSV：`t_us,mode,reason,zeroed,encoder_ok,x,q1,q2,q3,dx,dq1,dq2,dq3`，后八项单位 µm、µrad、µm/s、µrad/s。模式 0=禁能、1=已解锁、2=故障锁定；原因 0=正常、1=禁能、2=联锁、3=编码器、4=状态包络、5=周期异常、6=命令、7=驱动。零点只在钥匙关、动力反馈断、夹具参考触点有效且当前帧未移动时采集；并非自动寻找零点。
- 调试接口命令（每行 ASCII 换行结束）：`ZERO`、`RESET`、`STOP`、`ARM`、`U <递增序号> <归一化指令×1000 的整数>`。即使将来现场批准启用试车，USB 是**有超时的低幅试车接口**，不是实时稳摆策略。报文失效或停更超过 35 ms、联锁断开、角度/位置越界、DRV FAULT̅ 等都会撤销驱动并锁定。解锁必须先有新鲜零幅值请求；解锁帧本身不允许输出。GPIO 切方向前保持至少一帧零 PWM，切相后下一帧才可恢复输出。串口不能清除闭合钥匙条件下的故障。现场真实稳摆需 100 Hz 本地策略、原始观测与识别后的动力学参数；当前既没把仿真的 PPO 权重部署板上，也不开放绕过保护的试车模式。
- 机械名义输入是 22 齿 × 3 mm = 66 mm/输出圈，减速器 464.64 count/圈，约 0.14205 mm/count；这是**电机编码间接测位**，受反向间隙和同步带打滑影响，不能替代硬限位。关节 2048 PPR 即 8192 count/圈，每 count 约 0.04395°。必须用夹具独立核实绝对零位、导向和每通道符号，并用标尺测实际比例。
- #4882 的 1.3 kgf·cm 是堵转估算，不是连续运行力矩。22 齿 3 mm 节距轮折算堵转约 12.1 N、按[厂家性能表](https://www.pololu.com/product/4882/specs)高效点 0.19 kgf·cm 约 1.77 N，均未扣驱动/联轴器/带损及电流限制。**这套器件用于低能量打样，不等价于仿真 ±20 N，不保证三杆稳摆。** 现场先测小车质量/摩擦、轨迹所需的速度与力、实际热限制及两方向停机距离，再标定模型与决定是否换驱动，而非提高初始 PWM 去追仿真结果。
