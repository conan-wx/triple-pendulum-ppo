"""Render the verified disturbance state trace at native 1920x1080 / 24 fps.

运行：MUJOCO_GL=egl LP_NUM_THREADS=4 python -m 复现工具.渲染高清演示
No simulation steps are performed; recorded qpos/qvel are used solely for replay.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
W,H=1920,1080
SX,SY,SW,SH=44,166,1260,714
WORLD_COLORS=("#82dcff","#ffcd8e","#dfb2ff")
KEYS=("x_m","q1_rad","q2_rad","q3_rad","dx_m_s","dq1_rad_s","dq2_rad_s","dq3_rad_s")
FULL="三阶倒立摆_外力扰动与恢复_完整1080p.mp4"
PREVIEW="三阶倒立摆_五次外力扰动_24秒1080p.mp4"


class Encoder:
    def __init__(self,path,fps):
        self.path=path
        self.temp=path.with_name(path.stem+".tmp.mp4")
        self.p=subprocess.Popen([
            "ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y",
            "-f","rawvideo","-pix_fmt","rgb24","-video_size",f"{W}x{H}",
            "-framerate",str(fps),"-i","pipe:0","-an","-c:v","libx264","-threads","2",
            "-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-g",str(fps*2),
            "-movflags","+faststart",str(self.temp)
        ],stdin=subprocess.PIPE)
    def write(self,raw):
        self.p.stdin.write(raw)
    def finish(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg could not encode {self.path}")
        self.temp.replace(self.path)
        print(f"Completed {self.path}",flush=True)
    def abort(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()


def load_trace(folder):
    summary=json.loads((folder/"五次推力统计.json").read_text(encoding="utf-8"))
    with gzip.open(folder/"五次推力逐步记录.csv.gz","rt",newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    times=np.array([float(x["time_s"]) for x in rows])
    states=np.array([[float(x[k]) for k in KEYS] for x in rows])
    motor=np.array([float(x["motor_force_n"]) for x in rows])
    credit=np.array([float(x["continuous_in_band_s"]) for x in rows])
    if (not summary["configuration_passed"] or len(summary["pulses"])!=5
        or tuple(states[0])!=(0,np.pi,0,0,0,0,0,0)
        or not np.allclose(np.diff(times),.01,rtol=0,atol=1e-9)
        or not np.isclose(times[-1],summary["simulated_seconds"])
        or credit[-1]<60):
        raise ValueError("the exact-start five-push trace does not pass validation")
    return summary,times,states,motor,credit


class Composer:
    def __init__(self,source,summary):
        self.summary=summary
        self.pulses=summary["pulses"]
        self.capture=summary["capture_s"]
        regular=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        bold=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
        if not regular.is_file() or not bold.is_file():
            raise FileNotFoundError("install Noto Sans CJK before rendering")
        # Noto Sans CJK collections: index 2 is Simplified Chinese.
        self.f={(p,b):ImageFont.truetype(str(bold if b else regular),p,index=2)
                for p in (24,28,32,36,38,40,44,52,66) for b in (False,True)}
        self.bg,self.fg,self.muted,self.teal,self.orange=(
            "#091625","#eff7ff","#a6c0d9","#78f1d2","#ffb96e")
        self.model=mujoco.MjModel.from_xml_path(str(ROOT/"仿真程序"/"模型文件"/"三阶倒立摆.xml"))
        self.model.vis.global_.offwidth=SW
        self.model.vis.global_.offheight=SH
        self.data=mujoco.MjData(self.model)
        self.cart=self.model.body("cart").id
        self.model.geom("floor").group[:]=5
        camera=self.model.camera("front")
        camera.pos[:]=[0,-2.29,.188]
        camera.quat[:]=[np.sqrt(.5),np.sqrt(.5),0,0]
        camera.fovy[:]=47
        self.viz=mujoco.MjvOption()
        self.viz.geomgroup[5]=0
        self.renderer=mujoco.Renderer(self.model,height=SH,width=SW)

    def polygon(self,d,x0,y0,x1,sign):
        d.line((x0,y0,x1,y0), fill="#381b13",width=28)
        d.polygon(((x1+sign*18,y0),(x1-sign*50,y0-33),(x1-sign*50,y0+33)),fill="#381b13")
        d.line((x0,y0,x1-11*sign,y0),fill=self.orange,width=17)
        d.polygon(((x1+sign*8,y0),(x1-sign*45,y0-23),(x1-sign*45,y0+23)),fill=self.orange)

    def frame(self,t,state,motor,hold,preview=False):
        before=t<self.capture
        pulse=next((p for p in self.pulses if p["start_s"]-1e-9<=t
                    <p["start_s"]+p["duration_s"]-1e-9),None)
        prior=next((p for p in reversed(self.pulses) if p["start_s"]<=t),None)
        self.data.qpos[:]=state[:4]
        self.data.qvel[:]=state[4:]
        mujoco.mj_forward(self.model,self.data)
        self.renderer.update_scene(self.data,camera="front",scene_option=self.viz)
        flags=self.renderer.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
        flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0
        scene=self.renderer.render()
        frame=Image.new("RGB",(W,H),self.bg)
        frame.paste(Image.fromarray(scene),(SX,SY))
        d=ImageDraw.Draw(frame)
        def label(x,y,text,size,color=None,bold=False):
            d.text((x,y),text,font=self.f[size,bold],fill=color or self.fg,
                   anchor="lt")
        def box(x0,y0,x1,y1,r,fill,outline=None,width=1):
            d.rounded_rectangle((x0,y0,x1,y1),r,fill=fill,outline=outline,width=width)
        label(44,27,"物理仿真回放 · 非实物 · 原速",28,self.teal,True)
        label(44,81,"三阶倒立摆：起摆与受扰恢复",52,bold=True)
        label(1304,38,"前 24 秒预览 · 完整回放另附" if preview else "完整连续回放 · 无剪辑",
              28,self.muted,True)
        box(1334,166,1876,880,24,"#112539","#304c67",2)
        label(1366,195,"时变反馈起摆" if before else "强化学习直接稳摆",40,
              self.orange if before else self.teal,True)
        label(1366,260,"仿真时间",28,self.muted)
        label(1366,301,f"{t:05.2f} 秒",66,bold=True)
        label(1366,402,"各杆相对竖直方向的倾角",24,self.muted)
        angles=np.rad2deg((np.cumsum(state[1:4])+np.pi)%(2*np.pi)-np.pi)
        for n,(value,color) in enumerate(zip(angles,WORLD_COLORS),1):
            label(1366,455+(n-1)*64,f"第 {n} 杆",32,color)
            label(1578,449+(n-1)*64,f"{value:+7.2f}°",40,color,True)
        d.line((1366,655,1838,655),width=2,fill="#38526a")
        label(1366,678,f"车位 {state[0]:+.3f} 米",32)
        label(1366,726,f"驱动力 {motor:+.2f} 牛",32)
        label(1366,776,f"连续达标 {hold:.2f} 秒",32,self.teal,True)
        label(1366,825,"三杆目标均为 ±5°",24,self.muted)
        if pulse is not None:
            f=pulse["external_force_n"]
            label(74,188,f"外力：{'向右' if f>0 else '向左'} {f:+.0f} 牛",44,self.orange,True)
            x,y,z=self.data.xipos[self.cart]
            ppx=SH/(2*(y+2.29)*np.tan(np.deg2rad(47/2)))
            cx=SX+SW/2+x*ppx
            cy=SY+SH/2-(z-.188)*ppx
            sign=1 if f>0 else -1
            self.polygon(d,cx,cy-14,cx+sign*204,sign)
        elif prior is not None:
            end=prior["start_s"]+prior["duration_s"]
            rec=prior["recovery_after_release_s_10ms"]
            if t<=end+rec+1.4:
                label(74,188,"外力已撤，正在恢复" if t<end+rec else f"恢复至目标范围，用时 {rec:.2f} 秒",
                      38,self.teal,True)
        bottom=("完整仿真测得：末次推力后连续达标" if preview else "末次推力后连续达标")
        label(44,908,
              f"小车横向受推 {len(self.pulses)} 次  ·  {bottom} "
              f"{self.summary['final_strict_bounded_seconds_after_last_push']:.2f} 秒",32,bold=True)
        label(44,966,"从静止下垂开始；箭头为施加在小车上的外力，不是电机驱动力。",28,self.muted)
        bx,ex=44,1876
        yr=1035
        endtime=24.0 if preview else self.summary["simulated_seconds"]
        d.line((bx,yr,ex,yr),fill="#354c65",width=6)
        d.line((bx,yr,bx+(ex-bx)*min(t/endtime,1.0),yr),fill=self.teal,width=6)
        for p in self.pulses:
            u=bx+(ex-bx)*p["start_s"]/endtime
            d.line((u,yr-12,u,yr+12),fill=self.orange,width=4)
        return frame

    def close(self):
        self.renderer.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=ROOT/"试验记录"/"外力扰动")
    p.add_argument("--output",type=Path,default=ROOT/"runs"/"高清回放")
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--overwrite",action="store_true")
    a=p.parse_args()
    if a.fps<24:
        p.error("fps must be at least 24")
    summary,ts,data,motor,credit=load_trace(a.input)
    a.output.mkdir(exist_ok=True,parents=True)
    for f in (FULL,PREVIEW):
        if (a.output/f).exists() and not a.overwrite:
            p.error("output exists; add --overwrite")
    times=np.arange(int(round(ts[-1]*a.fps))+1)/a.fps
    states=np.column_stack([np.interp(times,ts,col) for col in data.T])
    motors=np.interp(times,ts,motor)
    credit_t=credit[np.clip(np.searchsorted(ts,times+1e-9,side="right")-1,0,len(credit)-1)]
    preview_frames=a.fps*24
    still_indices={0:"首帧",round(19.24*a.fps):"外力",round(20.42*a.fps):"恢复",len(times)-1:"末帧"}
    start=time.monotonic()
    comp=Composer(a.input,summary)
    full=Encoder(a.output/FULL,a.fps)
    prev=Encoder(a.output/PREVIEW,a.fps)
    try:
        for i,(t,state,mot,hold) in enumerate(zip(times,states,motors,credit_t)):
            frame=comp.frame(t,state,mot,hold)
            raw=frame.tobytes()
            full.write(raw)
            if i < preview_frames:
                # Same native frame, but explicitly mark the short output as
                # preview and remove progress differences that imply a full run.
                overlay=frame.copy()
                d=ImageDraw.Draw(overlay)
                d.rectangle((1293,20,1890,79),fill=comp.bg)
                d.text((1304,38),"前 24 秒预览 · 完整回放另附",
                       font=comp.f[28,True],fill=comp.muted,anchor="lt")
                d.rectangle((0,897,W,H),fill=comp.bg)
                d.text((44,908),"全部 5 次外力均在本段；完整 84 秒回放另附。",
                       font=comp.f[32,True],fill=comp.fg,anchor="lt")
                d.text((44,966),"从静止下垂开始；箭头为施加在小车上的外力，不是电机驱动力。",
                       font=comp.f[28,False],fill=comp.muted,anchor="lt")
                d.line((44,1035,1876,1035),fill="#354c65",width=6)
                d.line((44,1035,44+1832*t/24,1035),fill=comp.teal,width=6)
                for pulse in summary["pulses"]:
                    px=44+1832*pulse["start_s"]/24
                    d.line((px,1023,px,1047),fill=comp.orange,width=4)
                prev.write(overlay.tobytes())
                if i+1==preview_frames:
                    prev.finish()
            if i in still_indices:
                frame.save(a.output/("核验_"+still_indices[i]+".png"))
            if i%120==0:
                print(f"Frame {i}/{len(times)-1} t={t:.2f}s wall={time.monotonic()-start:.1f}s",flush=True)
        full.finish()
    finally:
        full.abort()
        prev.abort()
        comp.close()


if __name__=="__main__":
    main()
