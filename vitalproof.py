"""Real waveform replay and offline alarm verification research."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen
import zipfile

import numpy as np
import joblib
from scipy import signal
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import wfdb
from wfdb.processing import xqrs_detect


ROOT = Path(__file__).resolve().parent
BASE = "https://physionet.org/files"
SOURCES = {"bidmc": "bidmc/1.0.0", "alarms": "challenge-2015/1.0.0/training"}
ALIASES = {"ecg": ("II", "I", "V", "III", "MCL", "V1", "AVR", "AVL", "AVF"), "ppg": ("PLETH",),
           "abp": ("ABP", "ART")}
SECONDARY = ("ppg", "abp")
WINDOW_SECONDS = 12
SEED = 42


def download(url, path, mirror=None):
    if path.is_file() and path.stat().st_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            address = mirror if mirror is not None and attempt % 2 else url
            with urlopen(address, timeout=25) as response:
                body = response.read()
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(body)
            temporary.replace(path)
            return path
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def data_file(source, name):
    mirror = (f"https://archive.physionet.org/physiobank/database/challenge/2015/training/{name}"
              if source == "alarms" else None)
    return download(f"{BASE}/{SOURCES[source]}/{name}", ROOT / "data" / source / name, mirror)


def alarm_manifest():
    return data_file("alarms", "RECORDS").read_text().split()


def unpack_alarms(archive):
    root = ROOT / "data" / "alarms"
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as files:
        members = [item for item in files.infolist() if Path(item.filename).parent.name == "training"
                   and (Path(item.filename).suffix in (".mat", ".hea")
                        or Path(item.filename).name == "RECORDS")]
        if len(members) != 1501:
            raise ValueError(f"Expected 750 public records and a manifest; got {len(members)} members.")
        for item in members:
            path = root / Path(item.filename).name
            if not path.exists() or path.stat().st_size != item.file_size:
                partial = path.with_suffix(path.suffix + ".zip-part")
                with files.open(item) as source, partial.open("wb") as target:
                    shutil.copyfileobj(source, target)
                partial.replace(path)
    print(f"Cached {len(members)} archive members in {root}")


def verify_alarm_checksums(ids):
    manifest = data_file("alarms", "SHA256SUMS")
    entries = dict((name, digest) for digest, name in
                   (line.split(maxsplit=1) for line in manifest.read_text().splitlines()))
    for name in ["RECORDS", *(record + ext for record in ids for ext in (".hea", ".mat"))]:
        with (manifest.parent / name).open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        if checksum != entries.get(name):
            raise ValueError(f"Challenge 2015 checksum mismatch: {name}")
    return 2 * len(ids) + 1


def read_record(source, name):
    header = data_file(source, name + ".hea")
    data_file(source, name + (".dat" if source == "bidmc" else ".mat"))
    return wfdb.rdrecord(str(header.with_suffix("")))


class Replay:
    def __init__(self, record, end_seconds):
        if not np.isfinite(end_seconds) or end_seconds < 0:
            raise ValueError("The replay clock must be a finite, nonnegative time.")
        self.fs = record.fs
        self.cursor = min(record.sig_len, round(end_seconds * self.fs))
        names = [name.upper().strip().strip(",") for name in record.sig_name]
        self.channels = {
            key: record.p_signal[:, names.index(alias)]
            for key, aliases in ALIASES.items()
            if (alias := next((name for name in aliases if name in names), None))
        }
        self.ecg_lanes = [record.p_signal[:, index] for index, name in enumerate(names)
                          if name in ALIASES["ecg"]]
        self.acquired = {"ecg"} & self.available

    @property
    def available(self):
        return set(self.channels)

    def request(self, channel):
        if channel not in self.channels:
            return False
        self.acquired.add(channel)
        return True

    def window(self, channel):
        if channel not in self.acquired:
            raise PermissionError(f"Request {channel} before reading its samples.")
        return self._trailing_window(self.channels[channel])

    def ecg_windows(self):
        return [self._trailing_window(values) for values in self.ecg_lanes]

    def _trailing_window(self, values):
        start = max(0, self.cursor - round(WINDOW_SECONDS * self.fs))
        return values[start:self.cursor].copy()


def features(samples, fs, channel):
    finite = np.isfinite(samples)
    coverage = float(finite.mean()) if finite.size else 0.0
    if coverage < 0.75 or finite.sum() < fs * 2:
        return np.array([coverage, *([np.nan] * 8)])
    idx = np.arange(len(samples))
    clean = np.interp(idx, idx[finite], samples[finite])
    span = np.percentile(clean, 95) - np.percentile(clean, 5)
    if span <= 1e-9:
        return np.array([coverage, 0.0, 1.0, *([np.nan] * 6)])
    normalized = (clean - np.median(clean)) / span
    flat = np.mean(np.abs(np.diff(normalized)) < 1e-5)
    if channel == "ecg":
        # XQRS applies a refractory period and handles QRS polarity.
        peaks = xqrs_detect(clean, fs, verbose=False)
    else:
        sos = signal.butter(3, (0.5, 5), fs=fs, btype="bandpass", output="sos")
        filtered = signal.sosfiltfilt(sos, normalized)
        threshold = max(np.percentile(filtered, 80) - np.median(filtered), 0.03)
        peaks, _ = signal.find_peaks(filtered, distance=max(1, round(fs * 0.25)),
                                     prominence=threshold)
    rr = np.diff(peaks) / fs
    f, power = signal.periodogram(normalized, fs)
    pulse = (f >= 0.5) & (f <= 4)
    dominant = f[pulse][np.argmax(power[pulse])] if pulse.any() else np.nan
    high_noise = power[f > 20].sum() / max(power.sum(), 1e-12)
    return np.array([coverage, np.log1p(span), flat, len(peaks) * 60 * fs / len(samples),
                     np.median(rr) if rr.size else np.nan,
                     np.std(rr) if rr.size else np.nan, high_noise, dominant,
                     np.max(rr) if rr.size else np.nan])


def vector(channels, selected):
    values = [channels[name] for name in ("ecg", *selected)]
    gaps = [abs(channels["ecg"][3] - channels[name][3]) for name in selected]
    return np.concatenate([*values, gaps])


def extract_alarm(name):
    record = read_record("alarms", name)
    comments = [comment.lower().strip() for comment in record.comments]
    labels = [int(comment == "true alarm") for comment in comments
              if comment in ("true alarm", "false alarm")]
    if len(labels) != 1:
        raise ValueError(f"{name} has no unique alarm label.")
    replay = Replay(record, 300)
    if "ecg" not in replay.available or not replay.available.intersection(SECONDARY):
        return None
    extracted = {}
    for ch in sorted(replay.available):
        replay.request(ch)
        extracted[ch] = features(replay.window(ch), replay.fs, ch)
    return name, labels[0], comments[0], extracted


def usable(values):
    return values[0] >= 0.75 and np.isfinite(values[3]) and values[2] < 0.98


def entropy(probability):
    p = np.clip(probability, 1e-9, 1 - 1e-9)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


MASKS = [subset for size in range(3) for subset in combinations(SECONDARY, size)]


class AlarmModel:
    def fit(self, rows):
        self.heads = {}
        for selected in MASKS:
            eligible = [(label, channels) for _, label, _, channels in rows
                        if all(name in channels and usable(channels[name]) for name in selected)]
            labels = [label for label, _ in eligible]
            if len(set(labels)) < 2:
                continue
            model = make_pipeline(SimpleImputer(keep_empty_features=True),
                                  StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit([vector(channels, selected) for _, channels in eligible], labels)
            self.heads[selected] = model
        return self

    def probability(self, channels, selected):
        head = self.heads.get(selected)
        if head is None:
            return None
        return float(head.predict_proba([vector(channels, selected)])[0, 1])


def fit_acquisition(rows):
    observations = {}
    labels = [row[1] for row in rows]
    for train, dev in StratifiedKFold(4, shuffle=True, random_state=SEED).split(rows, labels):
        fitted = AlarmModel().fit([rows[index] for index in train])
        for index in dev:
            channels = rows[index][3]
            for selected in MASKS:
                if not all(name in channels and usable(channels[name]) for name in selected):
                    continue
                current = fitted.probability(channels, selected)
                if current is None:
                    continue
                for name in SECONDARY:
                    if name in selected or name not in channels:
                        continue
                    expanded = tuple(ch for ch in SECONDARY if ch in (*selected, name))
                    after = fitted.probability(channels, expanded) if usable(channels[name]) else current
                    if after is not None:
                        observations.setdefault((selected, name), []).append(
                            (vector(channels, selected), entropy(current) - entropy(after)))
    regressors = {}
    for key, samples in observations.items():
        if len(samples) >= 12:
            x, y = zip(*samples)
            regressor = make_pipeline(SimpleImputer(keep_empty_features=True),
                                      ExtraTreesRegressor(n_estimators=48, min_samples_leaf=12,
                                                          random_state=SEED, n_jobs=1))
            regressors[key] = regressor.fit(x, y)
    return regressors


def decide(model, gains, available, measure, policy, limit, cutoff):
    costs = {name: WINDOW_SECONDS for name in SECONDARY}
    observed = {"ecg": measure("ecg")}
    selected, spent, trace = (), 0, []
    remaining = [name for name in SECONDARY if name in available]
    probability = model.probability(observed, selected)
    initial_probability = probability
    while remaining:
        allowed = [name for name in remaining if spent + costs[name] <= limit]
        if not allowed:
            break
        expected = None
        if policy == "adaptive":
            choice = [(float(gains[selected, name].predict([vector(observed, selected)])[0]),
                       name) for name in allowed if (selected, name) in gains]
            if not choice:
                break
            expected, name = max(choice, key=lambda pair: pair[0] / costs[pair[1]])
            if expected <= 0.01:
                break
        else:
            name = allowed[0]
        remaining.remove(name)
        spent += costs[name]
        observed[name] = measure(name)
        expanded = tuple(ch for ch in SECONDARY if ch in (*selected, name))
        after = model.probability(observed, expanded) if usable(observed[name]) else None
        if after is not None:
            selected, probability = expanded, after
        trace.append({"request": name, "used": after is not None, "expected_bits": expected,
                      "probability": probability, "channel_seconds": spent})
    primary = observed["ecg"]
    conflict = any(abs(primary[3] - observed[name][3]) >= 35
                   for name in selected if usable(primary))
    quality_failure = not usable(primary) or any(not item["used"] for item in trace)
    if probability is None or conflict or quality_failure or (0.5 * cutoff < probability < cutoff):
        status = "abstain"
    else:
        status = "review" if probability <= 0.5 * cutoff else "retain"
    return {"status": status, "initial_probability": initial_probability,
            "probability": probability, "channel_seconds": spent,
            "trace": trace, "conflicting_rates": conflict, "quality_failure": quality_failure,
            "original_alarm_visible": True}


def report(results):
    true = [item for item in results if item["label"] == 1]
    false = [item for item in results if item["label"] == 0]
    def rate(rows, predicate):
        return sum(map(predicate, rows)) / len(rows) if rows else None
    return {"n": len(results), "true": len(true), "false": len(false),
            "true_alarm_recall": rate(true, lambda item: item["status"] == "retain"),
            "true_alarm_review_rate": rate(true, lambda item: item["status"] == "review"),
            "false_alarm_review_rate": rate(false, lambda item: item["status"] == "review"),
            "abstention_rate": rate(results, lambda item: item["status"] == "abstain"),
            "mean_channel_seconds": float(np.mean([item["channel_seconds"] for item in results])),
            "p95_decision_ms": float(np.percentile([item["decision_ms"] for item in results], 95))}


def evaluate(args):
    ids = alarm_manifest()
    if args.limit:
        ids = sorted(np.random.default_rng(SEED).choice(ids, args.limit, replace=False))
    if args.cached_only:
        ids = [name for name in ids if (ROOT / "data" / "alarms" / (name + ".mat")).is_file()
               and (ROOT / "data" / "alarms" / (name + ".hea")).is_file()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for row in pool.map(extract_alarm, ids) if row is not None]
    checked = verify_alarm_checksums(ids) if args.verify else None
    train, holdout = train_test_split(rows, test_size=0.25, random_state=SEED,
                                     stratify=[row[1] for row in rows])
    model = AlarmModel().fit(train)
    gains = fit_acquisition(train)
    results = {}
    for policy, budget in BUDGETS.items():
        predictions = []
        for name, label, alarm, channels in holdout:
            start = time.perf_counter()
            decision = decide(model, gains, channels, channels.__getitem__,
                              policy, budget, cutoff=0.5)
            predictions.append(dict(decision, record=name, label=label, alarm=alarm,
                                    decision_ms=(time.perf_counter() - start) * 1000))
        results[policy] = {"metrics": report(predictions), "predictions": predictions}
    output = {"data": SOURCES["alarms"], "seed": SEED, "source_records": len(ids),
              "versions": {package: version(package)
                           for package in ("wfdb", "numpy", "scipy", "scikit-learn")},
              "cached_only": args.cached_only, "source_ids": ids,
              "sha256_verified_files": checked,
              "excluded_missing_modalities": len(ids) - len(rows),
              "split": "record-disjoint; patient overlap cannot be excluded from public IDs",
              "train": [row[0] for row in train], "holdout": [row[0] for row in holdout],
              "seconds_per_channel": WINDOW_SECONDS, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    joblib.dump({"heads": model.heads, "gains": gains,
                 "holdout": output["holdout"]}, args.output.with_suffix(".joblib"))
    print(json.dumps({key: value["metrics"] for key, value in results.items()}, indent=2))


BUDGETS = {"ecg": 0, "fixed": WINDOW_SECONDS, "adaptive": WINDOW_SECONDS,
           "always": 2 * WINDOW_SECONDS}


def demo(args):
    record = read_record(args.source, args.record)
    replay = Replay(record, args.seconds if args.seconds is not None else
                    (300 if args.source == "alarms" else 20))
    step = 1 / replay.fs
    traces = {}
    requested = [] if args.task == "quality" else args.channels
    available = replay.available - ({"ppg", "abp"} if args.fault == "missing" else set())

    def measure(channel):
        if channel != "ecg":
            print(f"Requesting {channel.upper()} evidence at t={replay.cursor / replay.fs:g}s")
            if args.paced:
                time.sleep(1)
        replay.request(channel)
        y = replay.window(channel)
        if channel != "ecg":
            if args.fault == "flatline":
                y[:] = 0
            elif args.fault == "delayed":
                y[:] = np.nan
        t = (np.arange(replay.cursor - len(y), replay.cursor)) * step
        f = features(y, replay.fs, channel)
        if channel != "ecg" and args.fault == "conflict" and usable(f):
            f[3] = traces["ecg"][2][3] + 50
        traces[channel] = (t, y, f)
        print(f"{channel}: {len(y)} samples, coverage={f[0]:.3f}, rate={f[3]:.1f}")
        return f

    decision = None
    if args.model:
        # Only load a local artifact created by the evaluate command.
        fitted = joblib.load(args.model)
        if args.record not in fitted["holdout"] or args.source != "alarms" or replay.cursor != 300 * replay.fs:
            raise ValueError("Model demo requires a held-out alarm at 300 seconds.")
        model = AlarmModel()
        model.heads = fitted["heads"]
        print(f"Original monitor alarm active | {args.record} | t={replay.cursor / replay.fs:g}s")
        start = time.perf_counter()
        decision = decide(model, fitted["gains"], available, measure, args.policy,
                          BUDGETS[args.policy], cutoff=0.5)
        decision["replay_execution_ms"] = (time.perf_counter() - start) * 1000
        print(json.dumps(decision, indent=2))
    else:
        for channel in ("ecg", *requested):
            if channel in available:
                measure(channel)
            else:
                print(f"{channel}: unavailable")
    if args.task == "corroboration":
        rates = [float(f[3]) for _, _, f in traces.values()]
        print("Rate differences vs ECG (bpm):", [round(abs(rate - rates[0]), 2) for rate in rates[1:]])
    if traces and (args.plot or args.show):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(traces), 1, figsize=(10, 2.2 * len(traces)),
                                 sharex=True, squeeze=False, layout="constrained")
        title = f"VitalProof AI | {args.record} | recorded waveform replay"
        if decision:
            title += f"\nReview status: {decision['status']} | Original monitor alarm visible"
        fig.suptitle(title)
        for axis, (channel, (t, y, _)) in zip(axes[:, 0], traces.items()):
            axis.plot(t, y, lw=0.8)
            axis.set_ylabel(channel.upper())
            axis.grid(alpha=0.18)
        axes[-1, 0].set_xlabel("Recording time (s)")
        if args.plot:
            args.plot.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.plot, dpi=150)
        if args.show:
            plt.show()
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--source", choices=SOURCES, default="bidmc")
    fetch.add_argument("--records", nargs="+", default=["bidmc01"])
    fetch.add_argument("--archive", type=Path, help="Unpack the official Challenge 2015 ZIP.")
    run = sub.add_parser("evaluate")
    run.add_argument("--limit", type=int, help="Deterministic smoke run size; omit for all records.")
    run.add_argument("--workers", type=int, default=12)
    run.add_argument("--cached-only", action="store_true", help="Exploratory run on cached records.")
    run.add_argument("--verify", action="store_true", help="Verify files against PhysioNet SHA-256.")
    run.add_argument("--output", type=Path, default=ROOT / "outputs" / "vitalproof.json")
    for task in ("replay", "quality", "corroboration", "acquisition", "demo"):
        command = sub.add_parser(task)
        command.add_argument("--source", choices=SOURCES, default="bidmc")
        command.add_argument("--record", default="bidmc01")
        command.add_argument("--seconds", type=float)
        command.add_argument("--channels", nargs="*", choices=SECONDARY, default=["ppg"])
        command.add_argument("--model", type=Path, help="Local artifact generated by evaluate.")
        command.add_argument("--policy", choices=("ecg", "fixed", "adaptive", "always"), default="adaptive")
        command.add_argument("--fault", choices=("missing", "delayed", "flatline", "conflict"))
        command.add_argument("--paced", action="store_true", help="Pause before displaying a requested sensor.")
        command.add_argument("--plot", type=Path)
        command.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.task == "fetch":
        if args.archive:
            unpack_alarms(args.archive)
        else:
            for name in args.records:
                print(read_record(args.source, name).record_name)
    elif args.task == "evaluate":
        evaluate(args)
    else:
        demo(args)


if __name__ == "__main__":
    main()
