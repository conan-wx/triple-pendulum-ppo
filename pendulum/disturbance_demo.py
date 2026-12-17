"""External-push recovery demonstration, recorded from one continuous simulation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .env import TriplePendulumEnv
from .swingup import TriplePendulumSwingupEnv
from .swingup_control import SwingUpController

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "evidence/swingup/checkpoints/swingup-plan-4p8s-seed0.npz"
POLICY = ROOT / "evidence/sim/direct/policy/direct_262k_seed23.zip"
DEFAULT = ((7.0, .28, 8.0), (10.0, .30, -9.0), (13.0, .25, 10.0),
           (16.0, .34, -11.0), (19.0, .40, 12.0))
TRACE = "external-pushes.csv.gz"
SUMMARY = "external-pushes.json"
VIDEO = "三阶倒立摆_外力扰动后恢复_连续仿真.mp4"
OBS = ("x_m", "q1_rad", "q2_rad", "q3_rad", "dx_m_s",
       "dq1_rad_s", "dq2_rad_s", "dq3_rad_s")


@dataclass(frozen=True)
class Pulse:
    start: float
    duration: float
    force: float

    @property
    def end(self):
        return self.start + self.duration


def _pulse(spec):
    try:
        p = Pulse(*map(float, spec.split(":")))
        if not all(np.isfinite([p.start, p.duration, p.force])) or p.duration <= 0 or p.force == 0:
            raise ValueError
        return p
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("expected START:DURATION:NONZERO_NEWTON") from error


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(state, step, time, angles, phase, external_n, motor_n, hold, terminated):
    return {
        "step": step, "time_s": round(time, 8), **dict(zip(OBS, map(float, state))),
        "rod1_tilt_deg": float(angles[0]),
        "rod2_tilt_deg": float(angles[1]),
        "rod3_tilt_deg": float(angles[2]),
        "phase": phase, "external_force_n": external_n, "motor_force_n": motor_n,
        "continuous_in_band_s": hold, "terminated": int(terminated),
    }


def simulate(plan, policy, pulses, total, seed):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    meta = json.loads(policy.with_suffix(".train.json").read_text(encoding="utf-8"))
    if meta.get("policy_mode") != "direct":
        raise ValueError("expected a trusted direct PPO policy with matching metadata")
    num_steps = round(total / .01)
    if not np.isclose(total, num_steps * .01):
        raise ValueError("duration must be a multiple of the 10 ms control period")
    env = TriplePendulumSwingupEnv(max_steps=num_steps, angle_threshold_deg=5.0)
    dt = env.dt
    for pulse in pulses:
        for t in (pulse.start, pulse.end):
            if not np.isclose(t, round(t / dt) * dt, rtol=0, atol=1e-9):
                raise ValueError("pulse onset/offset must lie on control-step boundaries")
    ppo = PPO.load(policy, device="cpu")
    control = SwingUpController.from_env(
        env, checkpoint=plan,
        terminal_policy=lambda state: ppo.predict(
            np.asarray(state, dtype=np.float32), deterministic=True
        )[0],
    )
    obs, info = env.reset(seed=seed, options={"reset_scale": 0.0})
    cart_id = env.model.body("cart").id
    rows = [_record(info["true_observation"], 0, 0, np.rad2deg(info["abs_angles"]),
                    control.phase, 0.0, 0.0, 0.0, False)]
    failure = None
    try:
        for k in range(num_steps):
            t = k * dt
            forcing = next((p.force for p in pulses
                            if p.start - 1e-9 <= t < p.end - 1e-9), 0.0)
            u = control(obs)
            if forcing and control.phase != "stabilize":
                raise RuntimeError("pulse schedule began before terminal PPO acquired control")
            # xfrc_applied is a world-frame WRENCH at the cart body's center
            # of mass; only +X force is nonzero. No state or observation change.
            env.data.xfrc_applied.fill(0)
            env.data.xfrc_applied[cart_id, 0] = forcing
            obs, _, terminated, truncated, info = env.step(u)
            rows.append(_record(
                info["true_observation"], k + 1, info["sim_time"],
                np.rad2deg(info["abs_angles"]), control.phase, forcing,
                info["force"], info["upright_seconds"], terminated,
            ))
            if terminated or truncated:
                failure = info["failure_reason"]
                break
    finally:
        env.data.xfrc_applied.fill(0)
        env.close()
    metrics = _metrics(rows, pulses, plan, policy, total, seed, failure, control.capture_step)
    return rows, metrics


def _metrics(rows, pulses, plan, policy, total, seed, failure, capture_step):
    rows_after = [r for r in rows if r["phase"] == "stabilize"]
    capture = capture_step * .01 if capture_step is not None else None
    pulse_metrics = []
    for index, p in enumerate(pulses):
        stop = pulses[index + 1].start if index + 1 < len(pulses) else rows[-1]["time_s"]
        response = [r for r in rows_after if p.start < r["time_s"] <= stop]
        peak = max((abs(r[f"rod{i}_tilt_deg"]) for r in response for i in (1, 2, 3)),
                   default=None)
        peak_x = max((abs(r["x_m"]) for r in response), default=None)
        verified_reentry = None
        for r in response:
            # First confirmed one-second interval entirely AFTER force release.
            # The environment counts in-band at both ends of each 2ms interval.
            t = r["time_s"]
            if t >= p.end + 1 - 1e-8 and r["continuous_in_band_s"] >= 1 - 1e-8:
                verified_reentry = round(max(0., t - 1 - p.end), 6)
                break
        # Independent audit of the total force actually applied over control intervals.
        expected_impulse = p.force * p.duration
        impulse = sum(r["external_force_n"] * .01 for r in response
                      if r["time_s"] <= p.end + 1e-8)
        pulse_metrics.append({
            "start_s": p.start, "duration_s": p.duration, "external_force_n": p.force,
            "commanded_impulse_n_s": expected_impulse,
            "integrated_applied_impulse_n_s": round(impulse, 10),
            "angle_peak_deg_10ms_samples": peak, "cart_peak_abs_m_10ms_samples": peak_x,
            "recovery_after_release_s_10ms": verified_reentry,
        })
    last = rows[-1]
    strict = min(last["continuous_in_band_s"], max(0., last["time_s"] - pulses[-1].end))
    return {
        "scope": "one deterministic MuJoCo simulation, not physical hardware",
        "architecture": "nominal planned swing-up + TVLQR tracking + direct PPO hold",
        "method": "force pulses through MuJoCo xfrc_applied, world X force at cart COM; no state edits",
        "nominal_other_perturbations": "friction unchanged; no added delay or observation noise",
        "control_dt_s": .01, "integration_dt_s": .002,
        "reset_seed": seed, "reset_state": [rows[0][k] for k in OBS],
        "planned_output_duration_s": total, "simulated_seconds": last["time_s"],
        "capture_s": capture, "terminal_ppo_seconds": round(last["time_s"] - capture, 8) if capture is not None else None,
        "cart_peak_abs_m_10ms_samples": max(abs(r["x_m"]) for r in rows),
        "controls_peak_abs_n_10ms_samples": max(abs(r["motor_force_n"]) for r in rows),
        "recovery_rule": "After release, first entry into all three within ±5 deg that is confirmed by >=1 s at every 2 ms integration interval (entry rounded conservatively to 10 ms).",
        "final_strict_bounded_seconds_after_last_push": round(strict, 8),
        "failure": failure, "pulses": pulse_metrics,
        "plan_sha256": _hash(plan), "terminal_policy_sha256": _hash(policy),
        "configuration_passed": bool(
            failure is None and capture is not None and np.isclose(last["time_s"], total)
            and strict > 60
            and all(q["recovery_after_release_s_10ms"] is not None
                    and np.isclose(q["integrated_applied_impulse_n_s"], q["commanded_impulse_n_s"])
                    for q in pulse_metrics)
        ),
    }


def _save(output, rows, metrics):
    output.mkdir(parents=True, exist_ok=True)
    t = output / (TRACE + ".tmp")
    with gzip.open(t, "wt", newline="", encoding="utf-8") as fd:
        w = csv.DictWriter(fd, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    t.replace(output / TRACE)
    j = output / (SUMMARY + ".tmp")
    j.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    j.replace(output / SUMMARY)


def render(rows, metrics, video_path, fps):
    from PIL import Image, ImageDraw, ImageFont
    import imageio.v2 as imageio

    font_paths = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
    ]
    font = next((p for p in font_paths if p.is_file()), None)
    if not font:
        raise FileNotFoundError("install the Noto Sans CJK font (fonts-noto-cjk)")
    fonts = {i: ImageFont.truetype(str(font), i) for i in (10, 11, 12, 13, 15, 20)}
    width, height = 480, 286
    bg, pale, muted, teal, orange = "#081423", "#e9f4ff", "#b1c6de", "#69edce", "#ffb76e"
    simleft, simtop, simwidth, simheight = 10, 56, 310, 174
    data = np.array([[float(r[k]) for k in OBS] for r in rows])
    times = np.array([float(r["time_s"]) for r in rows])
    motor = np.array([float(r["motor_force_n"]) for r in rows])
    credit = np.array([float(r["continuous_in_band_s"]) for r in rows])
    sample_times = np.arange(int(np.floor(times[-1]*fps))+1)/fps
    sample = np.column_stack([np.interp(sample_times,times,col) for col in data.T])
    sample_motor = np.interp(sample_times,times,motor)
    capture = metrics["capture_s"]
    pulses = metrics["pulses"]
    world = TriplePendulumEnv()
    world.reset(seed=0)
    cart_id = world.model.body("cart").id
    cam = world.model.camera("front")
    cam.pos[:] = [0.,-2.58,.188]
    cam.quat[:] = [np.sqrt(.5),np.sqrt(.5),0,0]
    cam.fovy[:] = 42
    world.model.geom("floor").group[:] = 5
    options = mujoco.MjvOption()
    options.geomgroup[5] = 0
    renderer = mujoco.Renderer(world.model,height=simheight,width=simwidth)
    temp = video_path.with_name(video_path.stem + ".tmp.mp4")
    with imageio.get_writer(temp, fps=fps, codec="libx264", macro_block_size=2,
                            quality=None, pixelformat="yuv420p",
                            ffmpeg_params=["-preset","fast","-crf","24","-movflags","+faststart"]) as movie:
        try:
            for t,state,force in zip(sample_times,sample,sample_motor):
                active = next((p for p in pulses if p["start_s"] - 1e-9 <= t
                               < p["start_s"]+p["duration_s"]-1e-9),None)
                prior = next((p for p in reversed(pulses) if p["start_s"]<=t),None)
                # ONLY visualization replays recorded state; simulate() is a separate
                # continuous closed-loop run in which qpos/qvel are never edited.
                world.set_state(state[:4],state[4:])
                renderer.update_scene(world.data,camera="front",scene_option=options)
                frame=Image.new("RGB",(width,height),bg)
                frame.paste(Image.fromarray(renderer.render()),(simleft,simtop))
                d=ImageDraw.Draw(frame)
                def label(x,y,text,size=12,color=pale):
                    d.text((x,y),text,fill=color,font=fonts[size])

                label(11,5,"物理仿真回放 · 非实物 · 原速不剪辑",11,teal)
                label(11,24,"三阶倒立摆：起摆与受扰恢复",20)
                d.rounded_rectangle((326,56,469,229),radius=6,fill="#102539",outline="#34526a")
                label(336,62,"时变反馈起摆" if t<capture else "强化学习直接稳摆",
                      13,orange if t<capture else teal)
                label(336,84,f"仿真时间  {t:05.2f} 秒",12)
                a=np.rad2deg((np.cumsum(state[1:4])+np.pi)%(2*np.pi)-np.pi)
                for k,value in enumerate(a,1):
                    label(336,105+(k-1)*16,f"摆杆{k}  {value:+7.2f}°",11,
                          ("#77d7ff","#ffc882","#d3abff")[k-1])
                label(336,158,f"车位  {state[0]:+.3f} 米",11)
                label(336,175,f"驱动力  {force:+.2f} 牛",11)
                index = max(0,np.searchsorted(times,t+1e-9,side="right")-1)
                label(336,193,f"达标连续  {credit[index]:.2f} 秒",11)
                label(336,210,"三杆目标  ±5°",11,muted)

                if active:
                    push=active["external_force_n"]
                    x,y,z=world.data.xipos[cart_id]
                    unit_px=simheight/(2*(y+2.58)*np.tan(np.deg2rad(21)))
                    cx=simleft+simwidth/2+x*unit_px
                    cy=simtop+simheight/2-(z-.188)*unit_px
                    sign=1 if push>0 else -1
                    ex=cx+sign*51
                    d.line((cx,cy-5,ex,cy-5),fill=orange,width=4)
                    d.polygon(((ex,cy-5),(ex-sign*12,cy-12),(ex-sign*12,cy+2)),fill=orange)
                    d.rounded_rectangle((18,63,219,86),radius=5,fill="#422a21")
                    label(24,65,f"外力作用：{'向右' if push>0 else '向左'} {abs(push):.0f} 牛",13,orange)
                elif prior:
                    release=prior["start_s"]+prior["duration_s"]
                    recover=prior["recovery_after_release_s_10ms"]
                    if t < release+recover+1.2:
                        d.rounded_rectangle((18,63,231,86),radius=5,fill="#183044")
                        message=("外力已撤，正在恢复" if t<release+recover
                                 else f"恢复至目标范围：用时 {recover:.2f} 秒")
                        label(24,65,message,12,teal)
                label(11,237,"从静止下垂开始；外力只施加于小车，不改动仿真状态。",11)
                label(11,256,f"共 {len(pulses)} 次横向推力；末次扰动后持续达标 {metrics['final_strict_bounded_seconds_after_last_push']:.2f} 秒。",11,teal)
                movie.append_data(np.asarray(frame))
        finally:
            renderer.close()
            world.close()
    temp.replace(video_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--policy", type=Path, default=POLICY)
    p.add_argument("--pulse", type=_pulse, action="append",
                   help="repeat START:DURATION:SIGNED_NEWTON as needed")
    p.add_argument("--duration", type=float, default=84.0)
    p.add_argument("--seed", type=int, default=340001)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--output-dir", type=Path, default=Path("evidence/disturbance"))
    p.add_argument("--skip-video", action="store_true")
    p.add_argument("--render-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if not np.isfinite(args.duration) or args.duration <= 0 or args.fps < 1:
        p.error("duration must be finite and positive, and fps at least 1")
    out = args.output_dir
    video = out / VIDEO
    if args.render_only:
        if args.skip_video:
            p.error("--skip-video and --render-only are mutually exclusive")
        meta = json.loads((out / SUMMARY).read_text(encoding="utf-8"))
        with gzip.open(out / TRACE,"rt",newline="",encoding="utf-8") as fd:
            rows = list(csv.DictReader(fd))
    else:
        pulses = args.pulse or [Pulse(*x) for x in DEFAULT]
        if any(p.start <= 0 or p.end >= args.duration for p in pulses) or any(
            a.end >= b.start for a,b in zip(pulses,pulses[1:])
        ):
            p.error("pulses must be ordered, nonoverlapping and inside the recording")
        for file in (out/TRACE,out/SUMMARY):
            if file.exists() and not args.overwrite:
                p.error("outputs already exist; use --overwrite or a new directory")
        rows, meta = simulate(args.plan,args.policy,pulses,args.duration,args.seed)
        _save(out,rows,meta)
    print(json.dumps(meta,indent=2,ensure_ascii=False),flush=True)
    if not meta["configuration_passed"]:
        raise SystemExit("This configuration did not pass; see saved trace and summary.")
    if not args.skip_video:
        if video.exists() and not args.overwrite:
            p.error("video already exists; use --overwrite or a new directory")
        render(rows,meta,video,args.fps)
        print(f"Verified trace replay: {video}",flush=True)


if __name__ == "__main__":
    main()
