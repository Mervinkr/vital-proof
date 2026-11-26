"""Exercise auxiliary sensor reads on public synchronized recordings."""

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import neurokit2 as nk
import numpy as np
import wfdb

from vitalproof import ROOT, WINDOW_SECONDS, download, features, usable


S3 = "https://physionet-open.s3.amazonaws.com"


def byte_range(url, start, size):
    with urlopen(Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"}),
                 timeout=30) as response:
        if response.status != 206:
            raise OSError("Expected a partial waveform response.")
        data = response.read()
    if len(data) != size:
        raise OSError("The sample range is incomplete.")
    return data


def decode(header, begin, count, directory):
    info = wfdb.rdheader(str(header.with_suffix("")))
    if set(info.fmt) != {"16"} or any(info.byte_offset):
        raise ValueError("Range decoder expects packed format-16 WFDB data.")
    width = 2 * info.n_sig
    path = header.with_name(f"{info.record_name}-{begin}-{count}.bin")
    if not path.exists():
        path.write_bytes(byte_range(f"{directory}/{info.file_name[0]}", begin * width, count * width))
    raw = np.frombuffer(path.read_bytes(), "<i2").reshape(count, info.n_sig)
    values = np.where(raw == -32768, np.nan, raw)
    return (values - info.baseline) / info.adc_gain, info.fs


def motion_rms(values):
    centered = values - np.nanmean(values, axis=0)
    return float(np.sqrt(np.nanmean(np.sum(centered ** 2, axis=1))))


def run_but(record):
    url = f"{S3}/butqdb/1.0.0/{record}"
    directory = ROOT / "data" / "butqdb" / record
    names = ("ECG.hea", "ACC.hea", "ANN.csv")
    with ThreadPoolExecutor() as pool:
        ecg, acc, annotation = pool.map(
            lambda name: download(f"{url}/{record}_{name}", directory / f"{record}_{name}"), names)
    rows = np.genfromtxt(annotation, delimiter=",", dtype=np.int64, filling_values=0)
    checks = []
    for quality in (1, 2, 3):
        eligible = [(begin, end) for begin, end, label in rows[:, -3:]
                    if label == quality and begin > 0 and end - begin >= 2000]
        if not eligible:
            continue
        begin, end = max(eligible, key=lambda interval: interval[1] - interval[0])
        count = min(12000, end - begin + 1)
        ecg_data, fs = decode(ecg, int(begin - 1), int(count), url)
        acc_data, _ = decode(acc, int((begin - 1) // 10), int(count // 10), url)
        values = features(ecg_data[:, 0], fs, "ecg")
        quality_class = nk.ecg_quality(ecg_data[:, 0], sampling_rate=fs,
                                      method="zhao2018", approach="simple")
        checks.append({"annotated_quality": quality, "seconds": count / fs,
                       "rule_usable": bool(usable(values)), "motion_rms_mg": motion_rms(acc_data),
                       "neurokit_zhao2018": quality_class,
                       "ecg_peak_rate_bpm": float(values[3]) if np.isfinite(values[3]) else None})
    if not checks:
        raise ValueError("Could not find annotated ECG windows.")
    return {"record": record, "checks": checks}


def run_ptt(record):
    url = f"{S3}/pulse-transit-time-ppg/1.1.0/csv/{record}.csv"
    cache = ROOT / "data" / "ptt" / (record + "-first-4MiB.csv")
    if not cache.exists():
        data = byte_range(url, 0, 4 * 1024 * 1024)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data[:data.rindex(b"\n") + 1])
    with cache.open(newline="") as source:
        rows = list(csv.DictReader(source))[:WINDOW_SECONDS * 500]
    if len(rows) < WINDOW_SECONDS * 500:
        raise ValueError("The source range did not cover a complete replay window.")
    fields = ("ecg", "peaks", "pleth_1", "lc_1", "a_x", "a_y", "a_z")
    arrays = {field: np.array([float(row[field]) if row[field] else np.nan for row in rows])
              for field in fields}
    # Start from ECG and expose the real recorded values only as each lane is requested.
    values = features(arrays["ecg"], 500, "ecg")
    ppg = features(arrays["pleth_1"], 500, "ppg")
    pressure = arrays["lc_1"]
    acceleration = np.column_stack([arrays[k] for k in ("a_x", "a_y", "a_z")])
    return {"record": record, "clock_seconds": WINDOW_SECONDS,
            "ecg_reference_beats": int(np.nansum(arrays["peaks"])), "ecg_estimated_bpm": float(values[3]),
            "requests": [{"channel": "optical pulse", "estimated_bpm": float(ppg[3])},
                         {"channel": "attachment pressure", "raw_span": float(np.ptp(pressure))},
                         {"channel": "accelerometer", "motion_rms_m_s2": motion_rms(acceleration)}]}


def main():
    with ThreadPoolExecutor() as pool:
        but = pool.submit(run_but, "100001")
        ptt = pool.submit(run_ptt, "s1_walk")
        report = {"but_qdb": but.result(), "ptt_ppg": ptt.result(),
                  "scope": "Sample-level checks of real synchronized sensor channels"}
    path = ROOT / "outputs" / "sensor-checks.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
