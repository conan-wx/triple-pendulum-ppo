# Pico H 云端编译与离线测试记录

目标：RP2040 / `PICO_BOARD=pico`；Pico SDK 2.2.0，Arm GNU Toolchain 14.3.Rel1（GCC 14.3.1），picotool 2.2.0。源文件在 `firmware/`。构建时没有连接 Pico，也没有烧录、上电或进行实物测试。

## 执行过的命令（项目根目录）

环境变量 `PICO_SDK_PATH` 指向 Raspberry Pi Pico SDK 2.2.0，含 TinyUSB 子模块；将 `arm-none-eabi-gcc`、CMake、Ninja 加到 PATH 后：

```sh
cmake -S firmware -B /tmp/triple-pico-build -G Ninja -DPICO_BOARD=pico
cmake --build /tmp/triple-pico-build -j 6
cc -std=c11 -O2 -Wall -Wextra -Werror firmware/gate_core.c firmware/test_gate.c -lm -o /tmp/triple-gate-test
/tmp/triple-gate-test
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s hardware/control -v
sha256sum firmware/triple-pendulum-pico-monitor-only.uf2
```

- ARM EABI5 ELF 与 RP2040 UF2 均生成；检查了 UF2 全部块魔数、数目、地址范围和 RP2040 family ID。
- x86 C 原生测试通过：上电禁能、限幅和速度限制、A/B 四边沿、长延迟、状态越界、断联、驱动故障和人工复位锁定。
- Python 离线回放和故障门控 14 项通过。读取 SVG 验证 XML，文档的 16 个 GPIO 和固件 GPIO 一致；此项不等于实物通断、波形或安规验证。
- 构建缓存中 `TD_BENCH_JOG=OFF`，源码 `TD_VERIFIED_CALIBRATION=0`。**本产物仅遥测。PWM、SLEEP 和外部心跳不会使能；即便选择使用也应让 12 V 保持断开。** 不包括板载 PPO，不用于有动力试车。

## SHA-256

- [仅遥测 UF2](triple-pendulum-pico-monitor-only.uf2)：83968 B，`418d5a6789461e1c66d165c7ed79dc265c592a05d74fd832c467ce4686203177`
- ELF 构建产物（不随仓库发布）：721356 B，`12f916af3f0fbd16cda1cddda40f961c13ab2dade56b87f4ddd3da1fe09a78ee`

这些是本次实际产物的校验和。包括调试信息的 ELF 可因工具与本机构建目录变化而不同。现场还须验证接口电压、编码器漏计数、急停联锁、停机距离、热限制、控制延迟，以及后续策略的硬件在环和实物闭环。
