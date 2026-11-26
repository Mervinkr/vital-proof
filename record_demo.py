"""Record a VitalProof replay and its actual held-out comparison."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vitalproof import (AlarmModel, BUDGETS, Replay, WINDOW_SECONDS, decide, features,
                        read_record)


def render(path, title, detail, waveforms=(), table=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#101c28")
    fig.text(0.06, 0.91, "VITALPROOF AI  /  SIMULATED PATIENT MONITOR", color="#70ddd0",
             fontsize=14, weight="bold")
    fig.text(0.06, 0.82, title, color="#ffffff", fontsize=29, weight="bold")
    fig.text(0.06, 0.70, detail, color="#d2e6ed", fontsize=14, linespacing=1.5)
    fig.text(0.06, 0.055, "Research replay  |  Original monitor alarm remains visible",
             color="#adc0cc", fontsize=12)
    if table:
        ax = fig.add_axes([0.06, 0.19, 0.88, 0.43])
        ax.axis("off")
        grid = ax.table(cellText=table[1:], colLabels=table[0], cellLoc="center", loc="center")
        grid.auto_set_font_size(False)
        grid.set_fontsize(12)
        grid.scale(1, 2.45)
        for (row, _), cell in grid.get_celld().items():
            cell.set_facecolor("#193348" if row else "#244e62")
            cell.set_edgecolor("#101c28")
            cell.get_text().set_color("#eef7fb")
    else:
        for row, (name, t, y) in enumerate(waveforms):
            ax = fig.add_axes([0.10, 0.42 - 0.24 * row, 0.84, 0.18])
            ax.set_facecolor("#193348")
            ax.plot(t, y, color="#66ddc8" if row == 0 else "#ffd28e", linewidth=1.25)
            ax.set_ylabel(name.upper(), color="#eef7fb")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(colors="#adc0cc", labelleft=False)
            ax.grid(alpha=0.15)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def encode(work, path):
    manifest = work / "sequence.txt"
    manifest.write_text("".join(f"file '{i}.png'\nduration {seconds}\n" for i, seconds in
                                enumerate((6, 7, 8, 12))) + "file '3.png'\n", encoding="ascii")
    path.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
                    "-safe", "0", "-i", str(manifest), "-r", "25", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True)


def benchmark_demo(args, report):
    from threadpoolctl import threadpool_limits
    from vitalproof_benchmark import channel_features, classify, primary_features, query

    saved = joblib.load(args.report.with_suffix(".joblib"))
    candidates = [row for row in report["results"][args.policy]["predictions"]
                  if row["trace"] and row["trace"][0]["usable"] and row["label"] == 0
                  and row["status"] == "review"]
    if not candidates:
        raise ValueError("No held-out false alarm was flagged using an acquired sensor.")
    row = max(candidates, key=lambda item: item["initial_score"] - item["score"])
    name = row["record"]
    replay = Replay(read_record("alarms", name), 300)
    waveforms = []

    def measure(channel):
        replay.request(channel)
        data = replay.window(channel)
        time = 300 - (len(data) - np.arange(len(data))) / replay.fs
        waveforms.append((channel, time, data))
        if channel == "ecg":
            return primary_features(replay, row["alarm"])
        return channel_features(data, replay.fs, channel)

    with threadpool_limits(limits=1, user_api="openmp"):
        result = query(saved["heads"], saved["gains"], replay.available, measure, args.policy)
    threshold = saved["thresholds"][args.policy]
    result = classify(result, threshold)
    if result["status"] != row["status"] or not np.isclose(result["score"], row["score"]):
        raise RuntimeError("Fresh inference did not reproduce the held-out decision.")
    table = [["Policy", "True kept", "False reviewed", "Channel-s"]]
    for key, outcome in report["results"].items():
        metric = outcome["metrics"]
        total_true = metric["true_kept"] + metric["true_flagged"]
        total_false = metric["false_flagged"] + metric["false_kept"]
        table.append([key.replace("_", " "), f"{metric['true_kept']}/{total_true}",
                      f"{metric['false_flagged']}/{total_false}",
                      f"{metric['mean_channel_seconds']:.2f}"])
    reference = report["reference"]["pre_alarm_record_subset_only"]
    pre_alarm = report["results"][args.policy]["pre_alarm_record_subset_only"]
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        render(work / "0.png", "An ICU monitor raises an alarm",
               f"PhysioNet record {name}  |  {row['alarm'].replace('_', ' ')}\n"
               f"Initial ECG evidence score: {result['initial_score']:.3f}", waveforms[:1])
        sensor = result["trace"][0]["sensor"].upper()
        render(work / "1.png", f"Policy requests {sensor}",
               f"{args.policy.capitalize()} acquisition  |  {WINDOW_SECONDS} channel-seconds"
               "\nThe request reveals a real waveform from the same interval.", waveforms)
        render(work / "2.png", "Flagged for review",
               f"Combined evidence score: {result['score']:.3f}  |  Review threshold: {threshold:.3f}"
               "\nRecorded reference outcome: false alarm.", waveforms)
        render(work / "3.png", f"{report['holdout_n']} held-out alarm records",
               f"Challenge-cost score on {pre_alarm['n']} five-minute records: {pre_alarm['challenge_cost_score']:.1f} "
               f"for {args.policy}, {reference['challenge_cost_score']:.1f} for the archived winner.",
               table=table)
        encode(work, args.output)
    print(f"Recorded {name} with {args.policy} policy to {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=Path("outputs/vitalproof.json"))
    cli.add_argument("--policy", choices=("fixed", "adaptive"), default="fixed")
    cli.add_argument("--output", type=Path, default=Path("outputs/vitalproof-demo.mp4"))
    cli.add_argument("--benchmark", action="store_true", help="Render the alarm-aware benchmark report.")
    args = cli.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.benchmark:
        benchmark_demo(args, report)
        return
    predictions = report["results"][args.policy]["predictions"]
    # Use a clearly labeled demonstration example chosen after evaluation.
    examples = [row for row in predictions if row["trace"] and row["trace"][0]["used"]
                and row["status"] != "abstain"]
    if not examples:
        raise ValueError("No held-out episode used a second channel and reached a decision.")
    example = max(examples, key=lambda row: abs(row["probability"] - row["initial_probability"]))
    record_id = example["record"]
    replay = Replay(read_record("alarms", record_id), 300)
    waveforms = []

    def measure(name):
        replay.request(name)
        y = replay.window(name)
        t = 300 - (len(y) - np.arange(len(y))) / replay.fs
        waveforms.append((name, t, y))
        return features(y, replay.fs, name)

    saved = joblib.load(args.report.with_suffix(".joblib"))
    model = AlarmModel()
    model.heads = saved["heads"]
    result = decide(model, saved["gains"], replay.available, measure, args.policy,
                    BUDGETS[args.policy], cutoff=0.5)
    if result["status"] != example["status"] or not np.isclose(result["probability"], example["probability"]):
        raise RuntimeError("Fresh inference did not reproduce the held-out decision.")
    request = result["trace"][0]
    table = [["Policy", "True retain", "False review", "Abstained", "Channel-s"]]
    for name, data in report["results"].items():
        m = data["metrics"]
        table.append([name, f"{m['true_alarm_recall']:.1%}", f"{m['false_alarm_review_rate']:.1%}",
                      f"{m['abstention_rate']:.1%}", f"{m['mean_channel_seconds']:.2f}"])
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        initial = result["initial_probability"]
        after = result["probability"]
        render(work / "0.png", "An ICU monitor raises an alarm",
               f"PhysioNet record {record_id}  |  ECG available at the alarm timestamp\n"
               f"ECG-only model score for true alarm: {initial:.3f}", waveforms[:1])
        render(work / "1.png", f"Policy requests {request['request'].upper()}",
               f"{args.policy.capitalize()} acquisition  |  {WINDOW_SECONDS} channel-seconds"
               "\nThe replay exposes the recorded channel only after the request.", waveforms[:2])
        render(work / "2.png", f"Decision: {result['status'].upper()}",
               f"True-alarm score: {initial:.3f} → {after:.3f}  |  Reference: "
               + ("true alarm" if example["label"] else "false alarm"), waveforms[:2])
        render(work / "3.png", "Held-out record comparison",
               f"{report['results']['fixed']['metrics']['n']} held-out alarms  |  "
               "Patient-level independence could not be verified.", table=table)
        encode(work, args.output)
    print(f"Recorded {record_id} with {args.policy} policy to {args.output}")


if __name__ == "__main__":
    main()
