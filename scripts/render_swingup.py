"""Replay a complete swing-up acceptance trace with the actual MuJoCo visualizer."""

import argparse
import csv
import gzip
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pendulum.env import TriplePendulumEnv

FONTS = Path("/usr/share/fonts/truetype/dejavu")
CH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
BG = "#0e1928"
LINE = "#344a63"
PALE = "#edf5ff"
MUTED = "#a9bed4"
TEAL = "#6df3d1"
GOLD = "#ffc876"


def render(trajectory, episodes, output, fps, seed, scale):
    with episodes.open(encoding="utf-8", newline="") as fd:
        [trial] = [r for r in csv.DictReader(fd)
                   if r["start"] == "exact_hanging_rest" and int(r["seed"]) == seed]
    capture = float(trial["controller_capture_seconds"])
    terminal = float(trial["terminal_control_seconds"])
    hold = float(trial["longest_contiguous_sampled_seconds"])
    if trial["result"] != "passed" or min(terminal, hold) <= 60:
        raise ValueError("this replay requires a passing exact-start trace and >60 s PPO phase")
    op = gzip.open if trajectory.suffix == ".gz" else open
    with op(trajectory, "rt", encoding="utf-8", newline="") as fd:
        rows = [r for r in csv.DictReader(fd)
                if r["scenario"] == trial["scenario"] and r["start"] == trial["start"]
                and int(r["seed"]) == seed]
    time = np.array([float(r["time_s"]) for r in rows])
    qpos = np.array([[float(r[k]) for k in ("true_x_m","true_q1_rad","true_q2_rad","true_q3_rad")]
                     for r in rows])
    qvel = np.array([[float(r[k]) for k in ("true_dx_m_s","true_dq1_rad_s",
                                            "true_dq2_rad_s","true_dq3_rad_s")] for r in rows])
    force = np.array([float(r["applied_force_n"] or 0.) for r in rows])
    if (not np.allclose(np.diff(time),.01) or time[0] != 0 or
        not np.allclose(qpos[0],[0,np.pi,0,0],atol=1e-12) or
        not np.allclose(qvel[0],0,atol=1e-12) or
        not np.isclose(time[-1], float(trial["elapsed_seconds"]))):
        raise ValueError("trace must be complete from exact downward rest through the final sample")
    times = np.arange(int(np.floor(time[-1]*fps))+1)/fps
    # Explicitly displayed source time equals uncut video time; interpolate
    # raw relative angles before computing world angles to avoid wrap jumps.
    sampled = np.column_stack([np.interp(times,time,v) for v in (*qpos.T,*qvel.T,force)])
    w,h = 480*scale,272*scale
    base = TriplePendulumEnv()
    base.reset(seed=0)
    cam = base.model.camera("front")
    cam.pos[:] = [0.,-2.60,.188]
    cam.quat[:] = [np.sqrt(.5),np.sqrt(.5),0,0]
    cam.fovy[:] = 42
    base.model.geom("floor").group[:] = 5
    options = mujoco.MjvOption()
    options.geomgroup[5] = 0
    renderer = mujoco.Renderer(base.model,height=174*scale,width=299*scale)
    output.parent.mkdir(parents=True,exist_ok=True)

    def font(sz,bold=False,mono=False,zh=False):
        name = "DejaVuSansMono" if mono else "DejaVuSans"
        file = FONTS/(name+("-Bold" if bold else "")+".ttf")
        return ImageFont.truetype(str(CH if zh and CH.is_file() else file),sz*scale)

    f9,f10,f11,f13,f14,f18 = (font(i) for i in (9,10,11,13,14,18))
    mono13 = font(13,mono=True)
    mono10 = font(10,mono=True)
    accent_font = font(11,bold=True)
    head = font(17,bold=True)
    zh = font(10,zh=True)
    with imageio.get_writer(output,fps=fps,codec="libx264",macro_block_size=2,
                            quality=None,pixelformat="yuv420p",
                            ffmpeg_params=["-preset","fast","-crf","23","-movflags","+faststart"]) as video:
        try:
            for t,s in zip(times,sampled):
                x=s[0]
                base.set_state(s[:4],s[4:8])
                renderer.update_scene(base.data,camera="front",scene_option=options)
                scene=Image.fromarray(renderer.render())
                image=Image.new("RGB",(w,h),BG)
                image.paste(scene,(12*scale,55*scale))
                d=ImageDraw.Draw(image)

                def text(x,y,string,color=PALE,face=f11):
                    d.text((x*scale,y*scale),string,fill=color,font=face)

                def rr(x,y,xx,yy,r,color,outline=None):
                    d.rounded_rectangle((x*scale,y*scale,xx*scale,yy*scale),radius=r*scale,
                                        fill=color,outline=outline,width=scale)

                text(12,8,"MUJOCO SIMULATION / NOT HARDWARE",TEAL,accent_font)
                if CH.is_file():
                    text(336,8,"仿真回放 · 非实物",TEAL,zh)
                text(12,27,"TVLQR swing-up  →  direct PPO hold",PALE,head)
                rr(318,55,468,229,6,"#122338",LINE)
                after=t >= capture-1e-7
                text(328,63,"DIRECT PPO" if after else "TVLQR SWING-UP",TEAL if after else GOLD,accent_font)
                text(328,84,f"t  {t:05.2f} s",PALE,mono13)
                text(328,105,"ABSOLUTE TILT",MUTED,f10)
                angles = np.rad2deg((np.cumsum(s[1:4])+np.pi)%(2*np.pi)-np.pi)
                for i,(v,c) in enumerate(zip(angles,("#74d5f9","#ffce83","#c9a8ff"))):
                    text(328,120+i*15,f"R{i+1}  {v:+7.2f}°",c,mono10)
                text(328,174,f"x    {x:+.3f} m",PALE,mono10)
                text(328,192,f"F    {s[8]:+.2f} N",PALE,mono10)
                text(328,211,"HOLD TARGET  ±5°",MUTED,f9)
                text(12,237,"Exact downward rest  ·  1× speed  ·  uncut recorded state trace",MUTED,f10)
                text(12,253,f"Terminal PPO starts {capture:.2f} s  |  total measured angle-band hold: {hold:.2f} s",PALE,f10)
                video.append_data(np.asarray(image))
        finally:
            renderer.close()
            base.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory",type=Path)
    p.add_argument("episodes",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,default=340001)
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--scale",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    if a.fps<1:
        p.error("fps must be positive")
    render(a.trajectory,a.episodes,a.output,a.fps,a.seed,a.scale)


if __name__ == "__main__":
    main()
