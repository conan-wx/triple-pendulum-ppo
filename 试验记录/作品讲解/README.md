# 只推小车，怎么立住三根杆？

[下载 1080p 无声短片](https://raw.githubusercontent.com/conan-wx/triple-pendulum-ppo/main/试验记录/作品讲解/只推小车.mp4)

三处转轴没有电机。小车沿导轨加速、换向，把摆杆带到直立附近；第 4.80 仿真秒，PPO 接手。第五次外力是向右 12 N。撤力后，第一根杆继续向左偏，在 19.58 秒达到 11.52°。撤力 1.32 秒后，三根杆都回到 ±5° 内，并维持 63.28 秒。

画面里的杆和小车由 [MuJoCo 逐步记录](../外力扰动/五次推力逐步记录.csv.gz)驱动。拆解用于解释关节位置，不是加工图或实物录像。外力箭头表示施力方向，牛数取自相应试验。

可用 Blender 4.3 打开[暗棚机位.blend](暗棚机位.blend)看布景、模型与相机。连续动画由下列脚本生成。

## 重新渲染

在仓库根目录运行，需要 Blender 4.3、FFmpeg、Pillow 和 Noto Sans CJK SC 字体：

```bash
for shot in 受推 拆解 起摆 全程 四推 封面; do
  blender -b -t 2 -P 复现工具/拆解场景.py -- \
    --shot "$shot" --out "/tmp/倒立摆渲染/$shot"
done
python -m pip install pillow
python -m 复现工具.剪辑无声短片 --frames /tmp/倒立摆渲染 \
  --output /tmp/只推小车.mp4 --poster /tmp/只推小车.jpg
```

剪辑中的末次外力慢放与最后曲线缩时均有画面标注；读数始终给出仿真时间。
