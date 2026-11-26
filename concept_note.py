"""Export a two-page VitalProof submission note from the measured holdout."""

import argparse
import json
from pathlib import Path
import textwrap

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt


INK = "#132532"
ACCENT = "#006f66"


def page(number, title, subtitle, sections):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    fig.text(0.09, 0.94, "VITALPROOF AI  /  PHYSICAL AI HACKATHON", fontsize=10,
             color=ACCENT, weight="bold")
    fig.text(0.09, 0.877, title, fontsize=24, color=INK, weight="bold")
    fig.text(0.09, 0.84, subtitle, fontsize=10.5, color=ACCENT)
    cursor = 0.78
    for heading, body in sections:
        fig.text(0.09, cursor, heading, fontsize=13, color=INK, weight="bold")
        cursor -= 0.034
        for paragraph in body:
            lines = textwrap.wrap(paragraph, width=88, break_long_words=False,
                                  break_on_hyphens=False)
            for line in lines:
                fig.text(0.09, cursor, line, fontsize=10.4, color=INK)
                cursor -= 0.021
            cursor -= 0.016
        cursor -= 0.007
    if cursor < 0.066:
        raise ValueError("Concept note text exceeded the available page height.")
    fig.text(0.09, 0.041, f"RESEARCH PROTOTYPE                                      {number} / 2",
             fontsize=9, color=ACCENT)
    return fig


def benchmark_pages(result):
    adaptive = result["results"]["adaptive"]["metrics"]
    fixed = result["results"]["fixed"]["metrics"]
    ecg = result["results"]["ecg"]["metrics"]
    live = result["results"]["adaptive"]["pre_alarm_record_subset_only"]
    archive = result["reference"]["pre_alarm_record_subset_only"]
    n_true = adaptive["true_kept"] + adaptive["true_flagged"]
    n_false = adaptive["false_kept"] + adaptive["false_flagged"]
    return [
        page(1, "A monitor that asks for evidence", "AI / IoT in Healthcare  •  Simulation concept note", [
            ("Problem", [
                "ICU monitors can raise false arrhythmia alarms when recorded signals are noisy "
                "or inconsistent. VitalProof tests when a second recorded source is worth consulting.",
            ]),
            ("Perceive, decide, act", [
                "At the alarm timestamp, an alarm-aware classifier scores the previous 12 seconds "
                "of two ECG leads, including features from the final five seconds. The monitor's "
                "alarm category is available to the classifier.",
                "The adaptive controller estimates the information gained from PPG or arterial "
                "blood pressure. A request reveals the corresponding recorded waveform, and a "
                "separate classifier scores the combined evidence. The chart shows the resulting "
                "decision and the auxiliary waveform used.",
            ]),
            ("Replay and safeguards", [
                "The simulator supplies only pre-alarm samples. A review flag is advisory, and the "
                "original alarm stays visible. Quality failure leaves the alarm unflagged.",
                "Thresholds were chosen using out-of-fold development predictions with a 95% "
                "true-alarm retention target. Results below show the actual holdout performance.",
            ]),
        ]),
        page(2, "What the simulation measured", "Evaluation and readiness", [
            ("Public PhysioNet benchmark", [
                f"All {result['train_n'] + result['holdout_n']} records were checksum verified. The run used {result['train_n']} "
                f"development and {result['holdout_n']} holdout records. This public holdout was "
                "previously used to assess the prototype. Patient independence is unverified.",
            ]),
            ("Measured tradeoff", [
                f"The adaptive policy flagged {adaptive['false_flagged']} of {n_false} false alarms for "
                f"review, versus {fixed['false_flagged']} for fixed and {ecg['false_flagged']} for "
                f"ECG alone. It left {adaptive['true_kept']} of {n_true} true alarms unflagged, versus "
                f"{fixed['true_kept']} for fixed and {ecg['true_kept']} for ECG alone.",
                f"Adaptive acquisition exposed {adaptive['mean_channel_seconds']:.2f} additional "
                f"channel-seconds on average, versus {fixed['mean_channel_seconds']:.2f} for fixed.",
            ]),
            ("External reference", [
                f"On the {live['n']} five-minute holdout records, the published winning entry's "
                f"archived answers scored {archive['challenge_cost_score']:.1f} under the Challenge "
                f"formula and adaptive scored {live['challenge_cost_score']:.1f}. The published "
                "answers are supplied outputs from the public dataset.",
            ]),
            ("Readiness", [
                "The results demonstrate an offline simulation. Hospital integration, "
                "patient benefit, and physical power savings remain unmeasured.",
            ]),
        ]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("outputs/vitalproof.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/vitalproof-concept.pdf"))
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    result = json.loads(args.report.read_text(encoding="utf-8"))
    if args.benchmark:
        export(args.output, benchmark_pages(result))
        return
    measured = {k: v["metrics"] for k, v in result["results"].items()}
    sample = measured["fixed"]
    comparison = []
    for label, name in (("ECG only", "ecg"), ("Fixed acquisition", "fixed"),
                        ("Adaptive acquisition", "adaptive"), ("Always-on", "always")):
        m = measured[name]
        comparison.append(f"{label} retained {m['true_alarm_recall']:.1%} of true alarms, "
                          f"flagged {m['false_alarm_review_rate']:.1%} of false alarms for review, "
                          f"abstained on {m['abstention_rate']:.1%}, and exposed "
                          f"{m['mean_channel_seconds']:.2f} extra channel-seconds on average.")
    figures = [
        page(1, "A monitor that asks for evidence", "AI / IoT in Healthcare  •  Simulation concept note", [
            ("Problem", [
                "An ICU monitor can raise an alarm even when a corrupted waveform is the source "
                "of the apparent change. Reading every auxiliary sensor continuously is one way "
                "to obtain corroboration. VitalProof tests when a recorded source is worth consulting.",
                "The research question is whether a selective measurement policy can maintain "
                "useful alarm review decisions with less auxiliary waveform exposure.",
            ]),
            ("Perceive, decide, act", [
                "At an alarm timestamp, the simulator presents a trailing ECG window. A fitted "
                "classifier scores the signal using beat timing and basic quality features. "
                "A sensor action reveals the corresponding recorded PPG or arterial waveform.",
                "The fixed controller has a preferred sensor order. The adaptive controller "
                "uses estimated uncertainty reduction to select evidence under the same cap. "
                "After the request, the simulator logs the received evidence and any score change.",
                "The screen keeps the source alarm visible throughout. Poor or conflicting "
                "evidence can produce an abstention and leave the episode open for review.",
            ]),
            ("Simulation workflow", [
                "Real waveform replay → signal features → sensor decision → released waveform "
                "→ revised assessment. The recording demonstrates this path using a held-out "
                "example. A separate console can inject delayed, missing, or corrupted evidence.",
            ]),
        ]),
        page(2, "What the simulation measured", "Evaluation and readiness", [
            ("Public reference data", [
                f"The run started with {result['source_records']} public PhysioNet 2015 records. "
                f"The held-out split included {sample['n']} alarms, of which {sample['true']} were "
                f"labeled true and {sample['false']} false. Patient overlap cannot be excluded "
                "because the public record IDs do not establish patient identity.",
            ]),
            ("Held-out record results", comparison),
            ("Readiness and next validation", [
                "These results support a working research simulation and expose the cost of "
                "abstention. Channel-seconds are a simulation proxy. Physical power savings, "
                "clinical benefit, and the readiness of a live bedside device remain unmeasured.",
                "Public sources include PhysioNet Challenge 2015, BIDMC PPG and Respiration, "
                "and the corroboration and adaptive sensing studies (arXiv:2611.29025, 2604.10404).",
            ]),
        ]),
    ]
    export(args.output, figures)


def export(path, figures):
    path.parent.mkdir(exist_ok=True, parents=True)
    with PdfPages(path, metadata={"Title": "VitalProof AI — Concept note"}) as pdf:
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
