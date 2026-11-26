"""Local interactive monitor for the existing VitalProof replay and model."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from vitalproof import ROOT, Replay, read_record
from vitalproof_benchmark import channel_features, classify, primary_features, query


UI_POLICIES = ("adaptive", "fixed", "ecg", "always")
FAULTS = ("none", "missing", "delayed", "flatline")


class Monitor:
    def __init__(self, report_path):
        self.report = json.loads(report_path.read_text(encoding="utf-8"))
        self.fitted = joblib.load(report_path.with_suffix(".joblib"))
        results = self.report["results"]
        self.cases = {row["record"]: row["alarm"] for row in results["adaptive"]["predictions"]}
        if set(self.cases) != set(self.fitted["holdout"]):
            raise ValueError("The benchmark report and model artifact have different holdouts.")

    def catalog(self):
        return {"records": [{"id": name, "alarm": alarm} for name, alarm in self.cases.items()],
                "metrics": {name: self.report["results"][name]["metrics"] for name in UI_POLICIES}}

    def replay(self, name, policy, fault):
        if name not in self.cases or policy not in UI_POLICIES or fault not in FAULTS:
            raise ValueError("Choose a held-out record, valid policy, and replay condition.")
        alarm = self.cases[name]
        source = read_record("alarms", name)
        clock = Replay(source, 300)
        available = clock.available - ({"ppg", "abp"} if fault == "missing" else set())
        waves = {}

        def measure(channel):
            clock.request(channel)
            values = clock.window(channel)
            if channel != "ecg" and fault == "flatline":
                values[:] = 0
            if channel != "ecg" and fault == "delayed":
                values[:] = np.nan
            waves[channel] = {"fs": clock.fs,
                              "values": [float(v) if np.isfinite(v) else None for v in values]}
            if channel == "ecg":
                return primary_features(clock, alarm)
            return channel_features(values, clock.fs, channel)

        with threadpool_limits(limits=1, user_api="openmp"):
            row = query(self.fitted["heads"], self.fitted["gains"], available, measure, policy)
        result = classify(row, self.fitted["thresholds"][policy])
        return dict(result, record=name, alarm=alarm, reference=source.comments[1].lower().strip(),
                    available=sorted(available), waveforms=waves, time_seconds=300)


def handler(monitor):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, kind, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                self.respond((ROOT / "vitalproof_ui.html").read_bytes(), "text/html; charset=utf-8")
                return
            status = HTTPStatus.OK
            try:
                if url.path == "/api/catalog":
                    payload = monitor.catalog()
                elif url.path == "/api/replay":
                    params = parse_qs(url.query)
                    payload = monitor.replay(params.get("record", ["v811l"])[0],
                                             params.get("policy", ["adaptive"])[0],
                                             params.get("fault", ["none"])[0])
                else:
                    status, payload = HTTPStatus.NOT_FOUND, {"error": "Page not found."}
            except ValueError as exc:
                status, payload = HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            except OSError:
                status, payload = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "The local waveform could not be read."}
            self.respond(json.dumps(payload, allow_nan=False).encode("utf-8"),
                         "application/json; charset=utf-8", status)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--report", type=Path, default=ROOT / "outputs/vitalproof-benchmark.json")
    args = parser.parse_args()
    monitor = Monitor(args.report)
    with HTTPServer(("127.0.0.1", args.port), handler(monitor)) as server:
        print(f"VitalProof monitor running at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
