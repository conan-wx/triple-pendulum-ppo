"""Replay one evaluated episode with the MuJoCo renderer and burn in a simulation label."""
import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from pendulum.env import TriplePendulumEnv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--episode",type=int,default=1)
    p.add_argument("--controller",required=True)
    args=p.parse_args()
    with args.trajectory.open(encoding="utf-8", newline="") as f:
        rows=[r for r in csv.DictReader(f) if int(r["episode"])==args.episode]
    if len(rows)<2:
        p.error("episode needs at least two rows")
    time=np.array([float(r["sim_time_s"]) for r in rows])
    x=np.array([float(r["cart_position_m"]) for r in rows])
    angles=np.array([[float(r[f"rod{i}_abs_angle_deg"]) for i in (1,2,3)] for r in rows])
    grid=np.arange(time[0],time[-1]+1e-9,1/30)
    states=np.column_stack([np.interp(grid,time,y) for y in (x,*angles.T)])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    env=TriplePendulumEnv(render_mode="rgb_array")
    env.reset(seed=0)
    try:
        with imageio.get_writer(args.output,fps=30,codec="libx264",quality=8,macro_block_size=2) as out:
            for t,(xx,*aa) in zip(grid,states):
                env.set_state(np.r_[xx,np.diff(np.deg2rad(aa),prepend=0.)],np.zeros(4))
                im=Image.fromarray(env.render())
                d=ImageDraw.Draw(im)
                d.rounded_rectangle((18,17,942,88),radius=12,fill="#0e1827")
                d.text((36,25),"MUJOCO SIMULATION  /  "+args.controller,fill="#6ee7c3",font_size=22)
                d.text((36,58),f"t={t:4.2f} s    cart={xx:+.3f} m    absolute link angles: "+" / ".join(f"{a:+.2f}" for a in aa)+" deg",fill="#e5eef7",font_size=17)
                out.append_data(np.asarray(im))
    finally:
        env.close()


if __name__=="__main__":
    main()
