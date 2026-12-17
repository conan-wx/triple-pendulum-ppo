"""Render a schematic animation from a recorded MuJoCo state trace (not real video)."""

import argparse
import csv
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def read_trace(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = ("time_s", "x_m", "q1_rad", "q2_rad", "q3_rad", "u")
    data = np.array([[float(row[key]) for key in keys] for row in rows])
    if len(data) < 2 or not np.isfinite(data).all() or not (np.diff(data[:, 0]) > 0).all():
        raise ValueError("need two or more finite, strictly time-ordered samples")
    return data


def render(data, lengths, path, controller, fps=30):
    width, height = 960, 544
    reach = sum(lengths)
    scale = min(330/reach, 365/max(0.45, np.abs(data[:, 1]).max() + reach))
    rail_y = 440
    bg, fg, accent, gray = "#0d1726", "#eaf1fb", "#60e6c8", "#9aabc2"
    palette = (accent, "#71a5ff", "#ffd570")
    times = np.arange(data[0, 0], data[-1, 0] + 1e-9, 1/fps)
    data_i = np.column_stack([np.interp(times, data[:, 0], data[:, j]) for j in range(1, 6)])
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for t, (x, q1, q2, q3, u) in zip(times, data_i):
            frame = Image.new("RGB", (width, height), bg)
            d = ImageDraw.Draw(frame)
            d.text((38, 28), "MUJOCO SIMULATION", fill=accent, font_size=19)
            d.text((38, 56), "Triple inverted pendulum", fill=fg, font_size=32)
            d.text((38, 103), f"{controller}   /   Measured from simulated state trace", fill=gray, font_size=15)
            d.line((37, rail_y+13, 923, rail_y+13), fill="#536782", width=3)
            cx = width/2+x*scale
            d.rounded_rectangle((cx-39, rail_y-18, cx+39, rail_y+8), radius=5, fill="#b2c3d9")
            px, py = float(cx), rail_y-18
            absolute = np.cumsum([q1, q2, q3])
            for a, ell, color in zip(absolute, lengths, palette):
                nx, ny = px+ell*scale*math.sin(a), py-ell*scale*math.cos(a)
                d.line((px, py, nx, ny), width=8, fill=color)
                d.ellipse((px-6,py-6,px+6,py+6), fill=fg)
                px, py=nx, ny
            d.ellipse((px-5,py-5,px+5,py+5), fill=palette[-1])
            d.text((39, 489), f"t={t:5.2f} s    x={x:+.3f} m    u={u:+.2f}    absolute angles: "+ " / ".join(f"{x:+.1f}" for x in np.rad2deg(absolute))+" deg", fill=fg, font_size=17)
            writer.append_data(np.asarray(frame))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--lengths", type=float, nargs=3, required=True, metavar=("L1","L2","L3"))
    p.add_argument("--controller", required=True)
    args = p.parse_args()
    if min(args.lengths) <= 0:
        p.error("all link lengths must be positive")
    render(read_trace(args.trace), args.lengths, args.output, args.controller)


if __name__ == "__main__":
    main()
