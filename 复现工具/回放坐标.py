"""从外力扰动试验记录读取仿真时间和摆杆坐标。仅需 Python 标准库。

例：python -m 复现工具.回放坐标 0 3.07 4.80 19.00 19.58 20.72 84
角度是相邻杆之间的角度；世界坐标中 X 向右，Z 向上，转轴沿 Y。
输出的是仿真模型坐标。渲染场景可以整体平移；不得单独改变关节位置。
"""
import argparse
import bisect
import csv
import gzip
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "试验记录" / "外力扰动" / "五次推力逐步记录.csv.gz"
XML = ROOT / "仿真程序" / "模型文件" / "三阶倒立摆.xml"


def read_model(path=XML):
    root = ET.parse(path).getroot()
    body = root.find(".//body[@name='cart']")
    cart_height = float(body.get("pos").split()[2])
    parent = body
    lengths = []
    for i in range(1, 4):
        parent = parent.find(f"body[@name='rod{i}']")
        if tuple(map(float, parent.find("joint").get("axis").split())) != (0., 1., 0.):
            raise ValueError("仅支持模型中的 Y 向转轴")
        if i == 1:
            pivot_height = cart_height + float(parent.get("pos").split()[2])
        geom = tuple(map(float, parent.find(f"geom[@name='pole{i}']").get("fromto").split()))
        if geom[:5] != (0., 0., 0., 0., 0.) or geom[5] <= 0:
            raise ValueError("摆杆局部轴不再沿 +Z")
        lengths.append(geom[5])
    return pivot_height, tuple(lengths)


def read_trace(path=SOURCE):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        values = [tuple(float(r[k]) for k in ("time_s", "x_m", "q1_rad", "q2_rad", "q3_rad")) for r in rows]
    if not values or not all(math.isfinite(v) for row in values for v in row):
        raise ValueError("缺少记录或含非有限数据")
    times = [r[0] for r in values]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("时间戳必须严格递增")
    return times, [r[1:] for r in values]


def pose_at(t, trace, model):
    """返回 (小车处转轴, 第二转轴, 第三转轴, 杆端)，单位 m；范围外不外推。"""
    ts, states = trace
    if not ts[0] <= t <= ts[-1]:
        raise ValueError(f"仿真时间不在 {ts[0]}–{ts[-1]} s 范围内")
    j = bisect.bisect_left(ts, t)
    if ts[j] == t:
        state = states[j]
    else:
        w = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
        state = [a + (b - a) * w for a, b in zip(states[j - 1], states[j])]
    x, z = state[0], model[0]
    points = [(x, 0., z)]
    angle = 0.
    for length, q in zip(model[1], state[1:]):
        angle += q
        x += length * math.sin(angle)
        z += length * math.cos(angle)
        points.append((x, 0., z))
    return tuple(points)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("t", nargs="+", type=float, help="仿真时间，秒")
    args = cli.parse_args()
    tr, model = read_trace(), read_model()
    print("时间_s,轴一x_m,轴一z_m,轴二x_m,轴二z_m,轴三x_m,轴三z_m,末端x_m,末端z_m")
    for t in args.t:
        pts = pose_at(t, tr, model)
        print(",".join(f"{v:.6f}" for v in (t, *(v for p in pts for v in (p[0], p[2])))))


if __name__ == "__main__":
    main()
