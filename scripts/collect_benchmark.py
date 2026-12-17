"""Summarize same-seed simulated tests; never infer physical validation."""
from pathlib import Path
import csv
import json
import statistics


def aggregate(directory):
    s=json.loads((directory/"summary.json").read_text())
    with (directory/"episodes.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=s["episodes"] or [int(r["seed"]) for r in rows]!=s["reset_seeds"]:
        raise ValueError(f"row/seed mismatch: {directory}")
    if sum(int(r["success"]) for r in rows)!=s["successes"]:
        raise ValueError(f"success count mismatch: {directory}")
    means=lambda c: statistics.mean(float(x[c]) for x in rows)
    return {
        "conditions": {k:s[k] for k in ("reset_seeds","reset_scale","step_seconds","max_steps","success_angle_deg","hold_steps","cart_limit_m")},
        "successes":s["successes"],
        "episodes":s["episodes"],
        "success_rate_wilson_95":s["success_rate_wilson_95"],
        "mean_survival_s":s["mean_survival_seconds"],
        "mean_of_episode_peak_cart_displacement_m":means("cart_max_abs_m"),
        "mean_of_episode_rod_rms_deg":[means(f"rod{i}_rms_angle_deg") for i in (1,2,3)],
        "mean_abs_normalized_action":means("mean_abs_action"),
        "saturation_fraction":means("action_saturation_fraction"),
    }


def main():
    root=Path("evidence/sim")
    dirs=[d for d in sorted(root.iterdir()) if (d/"episodes.csv").is_file()]
    if not dirs:
        raise ValueError("no evidence/sim controller data")
    results={d.name:aggregate(d) for d in dirs}
    conditions=next(iter(results.values()))["conditions"]
    if any(x["conditions"]!=conditions for x in results.values()):
        raise ValueError("controller comparisons must have identical test conditions")
    out={
        "scope":"MuJoCo simulation; near-upright start only. No physical validation.",
        "conditions":conditions,
        "results":{k:{a:b for a,b in v.items() if a!="conditions"} for k,v in results.items()},
    }
    (root/"comparison.json").write_text(json.dumps(out,indent=2)+"\n")
    for mode,s in results.items():
        print(f"{mode}: {s['successes']}/{s['episodes']}, mean {s['mean_survival_s']:.3f}s")


if __name__=="__main__":
    main()
