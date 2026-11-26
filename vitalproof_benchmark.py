"""Compare a conservative, alarm-aware VitalProof policy with archived Challenge answers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from vitalproof import (ROOT, Replay, SEED, SECONDARY, WINDOW_SECONDS,
                        download, entropy, features, read_record, usable)


MASKS = ((), ("ppg",), ("abp",), ("ppg", "abp"))
ALARM_TYPES = ("asystole", "bradycardia", "tachycardia", "ventricular_flutter_fib",
               "ventricular_tachycardia")
REFERENCE = "https://archive.physionet.org/challenge/2015/sources/fplesinger-210.zip"
POLICIES = ("keep_all", "ecg", "fixed", "adaptive", "always")
MIN_TRAIN_RETAIN = 0.95


def channel_features(samples, fs, name):
    full = features(samples, fs, name)
    # A short window preserves alarm onset features that an average can dilute.
    recent = features(samples[-round(5 * fs):], fs, name)
    return np.concatenate((full, recent))


def primary_features(replay, alarm):
    leads = [channel_features(x, replay.fs, "ecg") for x in replay.ecg_windows()]
    if not leads:
        raise ValueError("Missing ECG primary channel.")
    lead0 = leads[0]
    lead1 = leads[1] if len(leads) >= 2 else np.full_like(lead0, np.nan)
    return np.concatenate((lead0, lead1, [abs(lead0[3] - lead1[3])],
                           [float(alarm == name) for name in ALARM_TYPES]))


def load_case(name):
    record = read_record("alarms", name)
    alarm, label = (comment.strip().lower() for comment in record.comments[:2])
    if alarm not in ALARM_TYPES or label not in {"true alarm", "false alarm"}:
        raise ValueError(f"Unexpected Challenge labels for {name}")
    replay = Replay(record, 300)
    data = {"ecg": primary_features(replay, alarm)}
    for channel in SECONDARY:
        if replay.request(channel):
            data[channel] = channel_features(replay.window(channel), replay.fs, channel)
    return name, alarm, int(label == "true alarm"), data


def vector(observed, mask):
    primary = observed["ecg"]
    return np.concatenate((primary, *(observed[name] for name in mask),
                           *(np.array([abs(primary[3] - observed[name][3]),
                                       abs(primary[12] - observed[name][12])]) for name in mask)))


def ready(observed, mask):
    return all(name in observed and usable(observed[name]) for name in mask)


def fit_heads(cases):
    heads = {}
    for mask in MASKS:
        rows = [(vector(observed, mask), label) for _, _, label, observed in cases
                if ready(observed, mask)]
        x, y = zip(*rows)
        heads[mask] = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=15, random_state=SEED
        ).fit(x, y)
    return heads


def probability(heads, observed, mask):
    return float(heads[mask].predict_proba([vector(observed, mask)])[0, 1])


def with_channel(mask, sensor):
    return tuple(name for name in SECONDARY if name in (*mask, sensor))


def collect_gains(heads, available, observations):
    before = probability(heads, available, ())
    for name in SECONDARY:
        if name not in available:
            continue
        after = probability(heads, available, (name,)) if ready(available, (name,)) else before
        observations.setdefault(name, []).append(
            (vector(available, ()), float(entropy(before) - entropy(after))))


def fit_gains(samples):
    models = {}
    for key, pairs in samples.items():
        x, y = zip(*pairs)
        models[key] = make_pipeline(SimpleImputer(keep_empty_features=True),
                                    ExtraTreesRegressor(n_estimators=48, min_samples_leaf=12,
                                                        random_state=SEED, n_jobs=1)).fit(x, y)
    return models


def query(heads, gains, available, measure, policy):
    observed = {"ecg": measure("ecg")}
    trace = []
    mask = ()
    score = probability(heads, observed, mask)
    initial = score
    options = [name for name in ("abp", "ppg") if name in available]
    if policy in ("keep_all", "ecg"):
        options = []
    if policy == "adaptive":
        gains_by_channel = [(float(gains[name].predict([vector(observed, ())])[0]), name)
                            for name in options if name in gains]
        if gains_by_channel:
            estimate, chosen = max(gains_by_channel)
            options = [chosen] if estimate > 0.01 else []
        else:
            options = []
    if policy == "fixed":
        options = options[:1]
    blocked = False
    for name in options:
        observed[name] = measure(name)
        updated = with_channel(mask, name)
        accepted = ready(observed, updated)
        if accepted:
            mask = updated
            score = probability(heads, observed, mask)
        else:
            blocked = True
        trace.append({"sensor": name, "usable": accepted, "score_after": score})
    lead_width = (len(observed["ecg"]) - 1 - len(ALARM_TYPES)) // 2
    primary_usable = (usable(observed["ecg"][:lead_width]) or
                      usable(observed["ecg"][lead_width:2 * lead_width]))
    return {"initial_score": initial, "score": score, "review_evidence": bool(primary_usable and not blocked),
            "trace": trace, "channel_seconds": WINDOW_SECONDS * len(trace)}


def select_threshold(dev):
    true_scores = sorted(row["score"] for row in dev if row["label"] and row["review_evidence"])
    allowance = int(np.floor(round(1 - MIN_TRAIN_RETAIN, 8) * sum(row["label"] for row in dev)))
    # Decisions use strict less-than, so ties at the boundary are retained.
    return true_scores[min(allowance, len(true_scores) - 1)] if true_scores else 0.0


def classify(row, threshold):
    return dict(row, status="review" if row["review_evidence"] and row["score"] < threshold
                else "keep", original_alarm_visible=True)


def evaluate(rows):
    tp = sum(row["label"] == 1 and row["status"] == "keep" for row in rows)
    fn = sum(row["label"] == 1 and row["status"] == "review" for row in rows)
    tn = sum(row["label"] == 0 and row["status"] == "review" for row in rows)
    fp = sum(row["label"] == 0 and row["status"] == "keep" for row in rows)
    return {"n": len(rows), "true_kept": tp, "true_flagged": fn, "false_flagged": tn,
            "false_kept": fp, "true_retention": tp / (tp + fn) if tp + fn else None,
            "false_review_rate": tn / (tn + fp) if tn + fp else None,
            "challenge_cost_score": 100 * (tp + tn) / (tp + tn + fp + 5 * fn),
            "mean_channel_seconds": (float(np.mean([row["channel_seconds"] for row in rows]))
                                     if rows and "channel_seconds" in rows[0] else None)}


def reference_case(holdout):
    archive = download(REFERENCE, ROOT / "data" / "reference-entries" / "fplesinger-210.zip")
    with ZipFile(archive) as source:
        raw = source.read("answers.txt").decode("ascii")
    answers = {name: int(value) for name, value in csv.reader(io.StringIO(raw))}
    rows = [{"record": name, "label": label, "status": "keep" if answers[name] else "review"}
            for name, _, label, _ in holdout]
    return {"source": REFERENCE, "answers_sha256": hashlib.sha256(raw.encode("ascii")).hexdigest(),
            "all_archived_answers": evaluate(rows),
            "pre_alarm_record_subset_only": evaluate([row for row in rows if row["record"].endswith("s")])}


def crossfit(train):
    strata = [f"{alarm}:{label}" for _, alarm, label, _ in train]
    partitions = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(train, strata))
    crossfit_heads = []
    gains_by_fold = []
    for fit, dev in partitions:
        heads = fit_heads([train[index] for index in fit])
        crossfit_heads.append(heads)
        observed_gains = {}
        for index in dev:
            collect_gains(heads, train[index][3], observed_gains)
        gains_by_fold.append(observed_gains)
    crossfit_predictions = {policy: [] for policy in POLICIES[1:]}
    pooled = {}
    for fold, (_, dev) in enumerate(partitions):
        inner = {}
        # Estimate the gain policy using only records inside this fold's fit set.
        fit, _ = partitions[fold]
        fit_cases = [train[index] for index in fit]
        inner_labels = [row[2] for row in fit_cases]
        inner_cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
        for inner_fit, inner_dev in inner_cv.split(fit_cases, inner_labels):
            heads = fit_heads([fit_cases[index] for index in inner_fit])
            for index in inner_dev:
                collect_gains(heads, fit_cases[index][3], inner)
        fold_gains = fit_gains(inner)
        for index in dev:
            _, _, label, observed = train[index]
            for policy, rows in crossfit_predictions.items():
                rows.append(dict(query(crossfit_heads[fold], fold_gains, observed,
                                       observed.__getitem__, policy), label=label))
        for key, values in gains_by_fold[fold].items():
            pooled.setdefault(key, []).extend(values)
    thresholds = {policy: select_threshold(rows) for policy, rows in crossfit_predictions.items()}
    return fit_gains(pooled), thresholds, {
        policy: evaluate([classify(row, thresholds[policy]) for row in rows])
        for policy, rows in crossfit_predictions.items()}


def benchmark(args):
    old = json.loads(args.split.read_text(encoding="utf-8"))
    ids = old["train"] + old["holdout"]
    with ThreadPoolExecutor(max_workers=8) as workers:
        lookup = dict((case[0], case) for case in workers.map(load_case, ids))
    train = [lookup[name] for name in old["train"]]
    holdout = [lookup[name] for name in old["holdout"]]
    heads = fit_heads(train)
    gains, thresholds, dev_metrics = crossfit(train)
    results = {}
    for policy in POLICIES:
        rows = [classify(dict(query(heads, gains, observed, observed.__getitem__, policy),
                              record=name, alarm=alarm, label=label), thresholds.get(policy, 0))
                for name, alarm, label, observed in holdout]
        results[policy] = {"metrics": evaluate(rows),
                           "pre_alarm_record_subset_only": evaluate([row for row in rows
                                                                     if row["record"].endswith("s")]),
                           "predictions": rows}
    report = {"scope": "Exploratory reuse of known public holdout; patient independence unverified.",
              "design": "Alarm-aware two-lead waveform classifier with training-only review thresholds.",
              "training_retain_target": MIN_TRAIN_RETAIN, "seed": SEED,
              "train_n": len(train), "holdout_n": len(holdout), "thresholds": thresholds,
              "development_metrics": dev_metrics, "reference": reference_case(holdout), "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    joblib.dump({"heads": heads, "gains": gains, "thresholds": thresholds, "holdout": old["holdout"]},
                args.output.with_suffix(".joblib"))
    print(json.dumps({policy: value["metrics"] for policy, value in results.items()}, indent=2))
    print(json.dumps(report["reference"], indent=2))


def replay(args):
    fitted = joblib.load(args.output.with_suffix(".joblib"))
    if args.record not in fitted["holdout"]:
        raise ValueError("Choose a previously held-out record.")
    record = read_record("alarms", args.record)
    clock = Replay(record, 300)
    alarm = record.comments[0].lower().strip()

    def measure(sensor):
        if sensor == "ecg":
            return primary_features(clock, alarm)
        print(f"Request {sensor.upper()} at 300s. Source alarm stays visible.")
        clock.request(sensor)
        return channel_features(clock.window(sensor), clock.fs, sensor)

    row = query(fitted["heads"], fitted["gains"], clock.available, measure, args.policy)
    print(json.dumps(classify(row, fitted["thresholds"].get(args.policy, 0)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evaluate", "replay"))
    parser.add_argument("--split", type=Path, default=ROOT / "outputs/vitalproof.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/vitalproof-benchmark.json")
    parser.add_argument("--record", default="b757l")
    parser.add_argument("--policy", choices=POLICIES, default="adaptive")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="openmp"):
        (benchmark if args.action == "evaluate" else replay)(args)


if __name__ == "__main__":
    main()
