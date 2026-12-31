"""Probe a public deployment using only fixed synthetic inputs."""

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

URL = "https://headline-lab-rahulteja23.vercel.app"
VERSION = "bb5ccde0ba2a"
CASES = [
    ("ready", None, 200, "ready"),
    (
        "ordinary",
        "City council announces new public park after months of debate",
        200,
        "REAL",
    ),
    ("rumour", "Shocking secret affair sparks divorce rumors", 200, "FAKE"),
    ("unknown", "Qzxwjk Vvzyyqq", 200, "ABSTAIN"),
    ("empty", "   ", 422, "expected_one_headline_1_to_300_characters"),
]


def probe(url, case, version):
    name, text, expected, outcome = case
    payload = None if text is None else json.dumps({"text": text}).encode()
    route = "/api/health" if text is None else "/api/predict"
    req = Request(url + route, payload, {"Content-Type": "application/json"})
    started = time.perf_counter()
    row = {"case": name, "ok": False}
    try:
        try:
            response = urlopen(req, timeout=15)
        except HTTPError as error:
            response = error
        with response:
            row["status"] = response.status
            data = json.load(response)
        label = data.get("label") or data.get("status") or data.get("error")
        row["server_ms"] = data["duration_ms"]
        row["ok"] = (
            row["status"] == expected
            and label == outcome
            and (expected != 200 or data["model_version"] == version)
            and math.isfinite(row["server_ms"])
            and row["server_ms"] >= 0
        )
    except (OSError, URLError, ValueError, KeyError, TypeError, AttributeError) as exc:
        row["error"] = type(exc).__name__
    row["roundtrip_ms"] = round(1000 * (time.perf_counter() - started), 2)
    return row


def report(rows, url, version):
    samples = sorted(
        row["roundtrip_ms"]
        for row in rows
        if row["ok"] and row["case"] not in ("empty", "ready")
    )
    return {
        "observed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoint": url,
        "expected_model": version,
        "probes": len(rows),
        "unexpected": sum(not row["ok"] for row in rows),
        "prediction_samples": len(samples),
        "median_roundtrip_ms": round(statistics.median(samples), 2)
        if samples
        else None,
        "p95_roundtrip_ms": samples[math.ceil(0.95 * len(samples)) - 1]
        if samples
        else None,
        "measurements": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--out", type=Path, default=Path("artifacts/probe.json"))
    args = parser.parse_args()
    rows = [probe(URL, case, VERSION) for _ in range(args.rounds) for case in CASES]
    result = report(rows, URL, VERSION)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    summary = json.dumps(
        {k: v for k, v in result.items() if k != "measurements"}, indent=2
    )
    print(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as f:
            f.write("## Synthetic HTTP checks\n\n```json\n" + summary + "\n```\n")
    return int(bool(result["unexpected"]))


if __name__ == "__main__":
    sys.exit(main())
